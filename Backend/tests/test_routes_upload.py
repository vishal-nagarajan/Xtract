"""
Step 4b — MAX_FILES_PER_UPLOAD cap, enforced before any file touches disk.
"""
import io

import pytest
from fastapi import BackgroundTasks, HTTPException, UploadFile

import app.api.routes_upload as routes_upload
from app.config import settings
from app.database import BlueprintFieldORM, BlueprintORM, ProjectORM

_JPEG_BYTES = b"\xff\xd8\xff" + b"0" * 32  # valid JPEG magic bytes for _validate_magic


def _fake_files(n):
    return [
        UploadFile(file=io.BytesIO(_JPEG_BYTES), filename=f"invoice_{i}.jpg")
        for i in range(n)
    ]


async def test_upload_rejects_over_the_cap_before_touching_disk(fake_user, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    files = _fake_files(settings.MAX_FILES_PER_UPLOAD + 1)  # 151

    with pytest.raises(HTTPException) as exc_info:
        await routes_upload.upload_files(
            background_tasks=BackgroundTasks(), files=files, current_user=fake_user
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == (
        f"Too many files: {settings.MAX_FILES_PER_UPLOAD + 1}. "
        f"Maximum {settings.MAX_FILES_PER_UPLOAD} per upload."
    )
    # Nothing should have been written — the cap check runs before the disk-streaming loop.
    assert list(tmp_path.iterdir()) == []


async def _make_project(session_factory, user, n_fields):
    async with session_factory() as session:
        session.add(user)
        project = ProjectORM(user_id=user.id, name="p")
        session.add(project)
        await session.flush()
        blueprint = BlueprintORM(project_id=project.id, name="b")
        session.add(blueprint)
        await session.flush()
        for i in range(n_fields):
            session.add(BlueprintFieldORM(blueprint_id=blueprint.id, field_key=f"f{i}",
                                          display_label=f"F{i}", field_type="string"))
        await session.commit()
        return str(project.id), str(blueprint.id)


async def test_upload_accepts_exactly_the_cap(fake_user, tmp_path, monkeypatch, patch_db):
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(routes_upload, "AsyncSessionLocal", patch_db)
    monkeypatch.setattr(routes_upload, "run_batch_processor", lambda *a, **k: None)
    project_id, blueprint_id = await _make_project(patch_db, fake_user, n_fields=1)
    files = _fake_files(settings.MAX_FILES_PER_UPLOAD)  # 150

    response = await routes_upload.upload_files(
        background_tasks=BackgroundTasks(), files=files, project_id=project_id,
        blueprint_id=blueprint_id, current_user=fake_user
    )

    assert response.total_files == settings.MAX_FILES_PER_UPLOAD
    assert len(list(tmp_path.iterdir())) == settings.MAX_FILES_PER_UPLOAD


async def test_upload_rejects_blueprint_without_fields(fake_user, tmp_path, monkeypatch, patch_db):
    """A blueprint with no fields would run a model call per page and return only confidence_score."""
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(routes_upload, "AsyncSessionLocal", patch_db)
    project_id, blueprint_id = await _make_project(patch_db, fake_user, n_fields=0)

    with pytest.raises(HTTPException) as exc_info:
        await routes_upload.upload_files(
            background_tasks=BackgroundTasks(), files=_fake_files(1), project_id=project_id,
            blueprint_id=blueprint_id, current_user=fake_user
        )

    assert exc_info.value.status_code == 400
    assert "no fields" in exc_info.value.detail
    assert list(tmp_path.iterdir()) == []
