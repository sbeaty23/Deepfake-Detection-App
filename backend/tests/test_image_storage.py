from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from uuid import UUID

import pytest

from services import image_storage
from services.image_storage import ImageStorage, ImageStorageError
from services.image_validation import ValidatedImage

FIXED_ID = UUID("12345678-1234-4abc-8def-123456789abc")


@pytest.fixture
def validated_image():
    # Storage treats these bytes as opaque. The API tests exercise real images.
    return ValidatedImage(
        data=b"original image bytes", image_format="PNG", content_type="image/png",
        width=32, height=24,
    )


def test_save_creates_directories_and_returns_portable_reference(tmp_path, validated_image):
    root = tmp_path / "private" / "uploads"
    result = ImageStorage(root).save(validated_image)

    assert result.image_id.version == 4
    assert result.reference == f"{result.image_id}.png"
    assert PurePosixPath(result.reference).parts == (result.reference,)
    assert PureWindowsPath(result.reference).parts == (result.reference,)
    assert (root / result.reference).read_bytes() == validated_image.data


def test_storage_roots_are_independent_of_current_directory(tmp_path, monkeypatch, validated_image):
    expected_default = Path(image_storage.__file__).resolve().parents[1] / "storage"
    other_directory = tmp_path / "cwd"
    other_directory.mkdir()
    storage = ImageStorage(tmp_path / "uploads")

    assert ImageStorage().root == expected_default
    monkeypatch.chdir(other_directory)
    assert ImageStorage().root == expected_default
    result = storage.save(validated_image)

    assert (tmp_path / "uploads" / result.reference).is_file()
    assert list(other_directory.iterdir()) == []


def test_save_rejects_root_under_frontend(tmp_path, monkeypatch, validated_image):
    frontend = tmp_path / "frontend"
    monkeypatch.setattr(image_storage, "FRONTEND_DIR", frontend)
    root = frontend / "public" / "uploads"

    with pytest.raises(ImageStorageError, match="outside the frontend"):
        ImageStorage(root).save(validated_image)

    assert not root.exists()


def test_uuid_collision_preserves_preexisting_file(tmp_path, monkeypatch, validated_image):
    monkeypatch.setattr(image_storage, "uuid4", lambda: FIXED_ID)
    existing = tmp_path / f"{FIXED_ID}.png"
    existing.write_bytes(b"preexisting image")

    with pytest.raises(ImageStorageError) as error:
        ImageStorage(tmp_path).save(validated_image)

    assert isinstance(error.value.__cause__, FileExistsError)
    assert existing.read_bytes() == b"preexisting image"
    assert list(tmp_path.iterdir()) == [existing]


def test_failed_write_removes_partial_file(tmp_path, monkeypatch, validated_image):
    monkeypatch.setattr(image_storage, "uuid4", lambda: FIXED_ID)
    destination = tmp_path / f"{FIXED_ID}.png"
    real_open = Path.open

    @contextmanager
    def fail_during_write(file):
        def write_prefix_then_fail(data):
            file.write(data[:4])
            file.flush()
            assert destination.stat().st_size == 4
            raise OSError("Simulated write failure")

        with file:
            yield SimpleNamespace(write=write_prefix_then_fail)

    def open_with_write_failure(path, mode="r", *args, **kwargs):
        file = real_open(path, mode, *args, **kwargs)
        if path == destination and mode == "xb":
            return fail_during_write(file)
        return file

    monkeypatch.setattr(Path, "open", open_with_write_failure)

    with pytest.raises(ImageStorageError, match="Could not write the image file"):
        ImageStorage(tmp_path).save(validated_image)

    assert list(tmp_path.iterdir()) == []


def test_delete_removes_only_requested_artifact_and_is_idempotent(tmp_path, validated_image):
    storage = ImageStorage(tmp_path)
    first = storage.save(validated_image)
    second = storage.save(validated_image)

    storage.delete(first.reference)
    storage.delete(first.reference)

    assert list(tmp_path.iterdir()) == [tmp_path / second.reference]


def test_delete_rejects_traversal_and_absolute_references(tmp_path):
    root = tmp_path / "uploads"
    root.mkdir()
    outside = tmp_path / f"{FIXED_ID}.png"
    outside.write_bytes(b"keep this file")

    for reference in (f"../{outside.name}", f"..\\{outside.name}", str(outside)):
        with pytest.raises(ImageStorageError, match="Invalid image storage reference"):
            ImageStorage(root).delete(reference)

    assert outside.read_bytes() == b"keep this file"


def test_delete_rejects_symlink_to_outside_file(tmp_path):
    root = tmp_path / "uploads"
    root.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"keep this file")
    link = root / f"{FIXED_ID}.png"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows does not grant this process permission to create symlinks")

    with pytest.raises(ImageStorageError, match="redirects to another path"):
        ImageStorage(root).delete(link.name)

    assert link.is_symlink()
    assert outside.read_bytes() == b"keep this file"
