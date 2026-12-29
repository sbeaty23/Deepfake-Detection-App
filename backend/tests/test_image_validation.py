from io import BytesIO

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import Headers

import main
from services.image_storage import ImageStorage
from services.image_validation import ValidatedImage, validate_image


@pytest.fixture
def storage_root(tmp_path, monkeypatch):
    root = tmp_path / "private" / "uploads"
    monkeypatch.setattr(main, "image_storage", ImageStorage(root))
    return root


@pytest.fixture
def client(storage_root):
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def make_image():
    """Generate real encoded images in memory, including a two-frame MPO."""
    def encode(image_format="PNG", size=(32, 24)):
        output = BytesIO()
        with Image.new("RGB", size, color="blue") as image:
            if image_format == "MPO":
                with Image.new("RGB", size, color="red") as second_frame:
                    image.save(
                        output, format="MPO", save_all=True,
                        append_images=[second_frame],
                    )
            else:
                image.save(output, format=image_format)
        return output.getvalue()

    return encode


@pytest.mark.parametrize(
    ("image_format", "content_type", "extension"),
    [
        ("JPEG", "image/jpeg", ".jpg"),
        ("PNG", "image/png", ".png"),
        ("WEBP", "image/webp", ".webp"),
    ],
)
def test_valid_upload_preserves_response(
    client, make_image, storage_root, image_format, content_type, extension,
):
    filename = f"portrait.{image_format.lower()}"
    data = make_image(image_format)
    response = client.post(
        "/api/analyze",
        files={"image": (filename, data, content_type)},
    )

    assert response.status_code == 200
    # Exact equality also prevents returning raw image bytes or new response fields.
    assert response.json() == {
        "success": True,
        "message": "Image uploaded and validated successfully.",
        "filename": filename,
        "detection_status": "not_configured",
    }
    stored_file, = storage_root.iterdir()
    assert stored_file.suffix == extension
    assert stored_file.read_bytes() == data


@pytest.mark.parametrize(
    ("image_format", "content_type"),
    [
        ("JPEG", "image/jpeg"), ("PNG", "image/png"),
        ("WEBP", "image/webp"), ("MPO", "image/jpeg"),
    ],
)
def test_service_preserves_validated_image(make_image, image_format, content_type):
    data = make_image(image_format)
    upload = UploadFile(
        file=BytesIO(data), filename="portrait",
        headers=Headers({"content-type": content_type}),
    )
    try:
        validated = validate_image(upload)
    finally:
        upload.file.close()

    assert isinstance(validated, ValidatedImage)
    assert validated.data == data
    assert validated.image_format == image_format
    assert validated.content_type == content_type
    assert (validated.width, validated.height) == (32, 24)


def test_mpo_remains_accepted_as_jpeg(client, make_image, storage_root):
    data = make_image("MPO")
    with Image.open(BytesIO(data)) as image:
        assert image.format == "MPO"
        assert image.n_frames == 2

    response = client.post(
        "/api/analyze", files={"image": ("portrait.mpo", data, "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["filename"] == "portrait.mpo"
    stored_file, = storage_root.iterdir()
    assert stored_file.suffix == ".mpo"
    assert stored_file.read_bytes() == data


@pytest.mark.parametrize("content_type", ["text/plain", "image/gif", "image/mpo"])
def test_unsupported_mime_type(client, make_image, content_type):
    response = client.post(
        "/api/analyze",
        files={"image": ("portrait.png", make_image(), content_type)},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Only JPEG, PNG, and WebP images are allowed."}


@pytest.mark.parametrize(
    ("image_format", "content_type"),
    [
        ("PNG", "image/jpeg"), ("JPEG", "image/png"),
        ("WEBP", "image/jpeg"), ("MPO", "image/png"), ("GIF", "image/jpeg"),
    ],
)
def test_mime_format_mismatch(client, make_image, image_format, content_type):
    response = client.post(
        "/api/analyze",
        files={"image": ("portrait", make_image(image_format), content_type)},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Image content does not match its file type."}


def test_empty_upload(client):
    response = client.post(
        "/api/analyze", files={"image": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "The uploaded file is empty."}


def test_corrupted_image(client, storage_root):
    response = client.post(
        "/api/analyze", files={"image": ("bad.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid or corrupted image file."}
    assert not storage_root.exists()


@pytest.mark.parametrize("filename", ["../../portrait.jpg", r"..\..\portrait.jpg"])
def test_upload_filename_cannot_control_storage_destination(
    client, make_image, storage_root, filename,
):
    data = make_image()
    for _ in range(2):
        response = client.post(
            "/api/analyze", files={"image": (filename, data, "image/png")},
        )
        assert response.status_code == 200

    stored_files = list(storage_root.iterdir())
    assert len(stored_files) == 2
    for stored_file in stored_files:
        assert stored_file.suffix == ".png"
        assert "portrait" not in stored_file.name
        assert stored_file.read_bytes() == data
    assert not (storage_root.parent / "portrait.jpg").exists()
    assert not (storage_root.parent.parent / "portrait.jpg").exists()


def test_storage_failure_returns_generic_server_error(client, make_image, storage_root):
    # A regular file at the storage root makes directory creation fail.
    storage_root.parent.mkdir()
    storage_root.write_bytes(b"existing file")
    response = client.post(
        "/api/analyze", files={"image": ("portrait.png", make_image(), "image/png")},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Could not store the uploaded image."}
    assert storage_root.read_bytes() == b"existing file"


def test_png_integrity_failure(client, make_image):
    data = bytearray(make_image())
    # Damage the IDAT checksum while preserving readable format/dimension headers.
    idat_start = data.index(b"IDAT")
    idat_length = int.from_bytes(data[idat_start - 4:idat_start], "big")
    data[idat_start + 4 + idat_length] ^= 1

    response = client.post(
        "/api/analyze", files={"image": ("bad.png", bytes(data), "image/png")},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid or corrupted image file."}


def test_full_decoding_rejects_truncated_jpeg(client, make_image):
    data = make_image("JPEG")[:-2]  # Remove the JPEG end marker.
    # Header verification alone accepts this file; full decoding must reject it.
    with Image.open(BytesIO(data)) as image:
        image.verify()

    response = client.post(
        "/api/analyze", files={"image": ("truncated.jpg", data, "image/jpeg")},
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid or corrupted image file."}


def test_oversized_file(client):
    response = client.post(
        "/api/analyze",
        files={"image": ("large.png", b"x" * (5 * 1024 * 1024 + 1), "image/png")},
    )
    assert response.status_code == 413
    assert response.json() == {"detail": "The image must be 5 MB or smaller."}


@pytest.mark.parametrize("size", [(6001, 1), (1, 6001), (5000, 4001)])
def test_excessive_dimensions_rejected_before_decoding(client, make_image, monkeypatch, size):
    data = make_image(size=size)

    def unexpected_decode(*args, **kwargs):
        pytest.fail("Oversized dimensions must be rejected before decoding pixels")

    monkeypatch.setattr(Image.Image, "load", unexpected_decode)
    response = client.post(
        "/api/analyze", files={"image": ("large.png", data, "image/png")},
    )
    assert response.status_code == 413
    assert response.json() == {"detail": "Image dimensions are too large."}


@pytest.mark.parametrize("size", [(6000, 1), (1, 6000), (5000, 4000)])
def test_dimension_boundaries_are_allowed(client, make_image, size):
    response = client.post(
        "/api/analyze", files={"image": ("boundary.png", make_image(size=size), "image/png")},
    )
    assert response.status_code == 200


def test_file_size_boundary_is_allowed(client, make_image):
    data = make_image().ljust(5 * 1024 * 1024, b"\0")
    response = client.post(
        "/api/analyze", files={"image": ("boundary.png", data, "image/png")},
    )
    assert response.status_code == 200


def test_missing_multipart_image_field(client, make_image):
    response = client.post(
        "/api/analyze", files={"file": ("portrait.png", make_image(), "image/png")},
    )
    assert response.status_code == 422
    # FastAPI's existing missing-field response is structured, unlike service errors.
    assert response.json()["detail"][0]["loc"] == ["body", "image"]


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5173"])
def test_cors_preflight(client, origin):
    response = client.options(
        "/api/analyze",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert response.headers["access-control-allow-methods"] == "POST"
