"""
Supabase Storage client for Excel report persistence.

Files are stored in the private bucket 'xtract-excel' under the path:
  {user_id}/{job_id}.xlsx

The service role key bypasses all bucket policies, so the bucket can stay
private — no public URLs are ever generated.
"""
import logging
from pathlib import Path

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

BUCKET = "xtract-excel"
EXCEL_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _object_url(key: str) -> str:
    return f"{settings.SUPABASE_URL}/storage/v1/object/{BUCKET}/{key}"


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.SUPABASE_SERVICE_KEY}"}


def _local_path(key: str) -> Path | None:
    """Local single-user mode: LOCAL_STORAGE_DIR set → files live on disk, not Supabase."""
    if not settings.LOCAL_STORAGE_DIR:
        return None
    return Path(settings.LOCAL_STORAGE_DIR) / BUCKET / key


def storage_key(user_id: str, job_id: str) -> str:
    """Canonical storage path for a job's Excel file."""
    return f"{user_id}/{job_id}.xlsx"


def is_storage_key(excel_path: str) -> bool:
    """Distinguishes a Supabase storage key from a legacy local filesystem path."""
    return not excel_path.startswith("/")


async def upload_excel(user_id: str, job_id: str, local_path: Path) -> str:
    """Upload local Excel file to Supabase Storage. Returns the storage key."""
    key = storage_key(user_id, job_id)
    file_bytes = local_path.read_bytes()
    if (dest := _local_path(key)) is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(file_bytes)
        logger.info(f"Excel stored locally: {dest} ({len(file_bytes):,} bytes)")
        return key

    async with httpx.AsyncClient(timeout=120) as client:
        res = await client.post(
            _object_url(key),
            content=file_bytes,
            headers={
                **_headers(),
                "Content-Type": EXCEL_MIME,
                "x-upsert": "true",
            },
        )

    if res.status_code not in (200, 201):
        raise RuntimeError(f"Storage upload failed [{res.status_code}]: {res.text}")

    logger.info(f"Excel uploaded: {key} ({len(file_bytes):,} bytes)")
    return key


async def download_excel(key: str) -> bytes:
    """Fetch Excel bytes from Supabase Storage."""
    if (src := _local_path(key)) is not None:
        if not src.exists():
            raise RuntimeError(f"Storage download failed [404]: {src}")
        return src.read_bytes()
    async with httpx.AsyncClient(timeout=120) as client:
        res = await client.get(_object_url(key), headers=_headers())

    if res.status_code != 200:
        raise RuntimeError(f"Storage download failed [{res.status_code}]: {res.text}")

    return res.content


async def create_signed_url(key: str, expires_in: int = 300) -> str:
    """Return a short-lived signed URL for direct client download from Supabase Storage."""
    async with httpx.AsyncClient(timeout=30) as client:
        res = await client.post(
            f"{settings.SUPABASE_URL}/storage/v1/object/sign/{BUCKET}/{key}",
            json={"expiresIn": expires_in},
            headers=_headers(),
        )
    if res.status_code != 200:
        raise RuntimeError(f"Signed URL creation failed [{res.status_code}]: {res.text}")
    data = res.json()
    signed_path = data.get("signedURL") or data.get("signedUrl") or ""
    if not signed_path:
        raise RuntimeError(f"No signedURL in response: {data}")
    if signed_path.startswith("http"):
        return signed_path
    return f"{settings.SUPABASE_URL}{signed_path}"


async def delete_excel(key: str) -> None:
    """Remove an Excel file from Supabase Storage (best-effort, errors are logged not raised)."""
    if (src := _local_path(key)) is not None:
        src.unlink(missing_ok=True)
        return
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            res = await client.delete(_object_url(key), headers=_headers())
        if res.status_code not in (200, 204):
            logger.warning(f"Storage delete returned {res.status_code} for key: {key}")
        else:
            logger.info(f"Excel deleted from storage: {key}")
    except Exception as e:
        logger.warning(f"Storage delete failed for {key}: {e}")
