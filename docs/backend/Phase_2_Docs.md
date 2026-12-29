# Backend documentation

**Project:** Deepfake Detection App  
**Scope:** Reviewed local backend implementation through image-validation and safe-storage milestones (December 2026).

For implementation history, remaining work and integration guidance, see [Backend handoff](BACKEND_HANDOFF.md).

## 1. Overview

The FastAPI backend accepts photographs from the React frontend, validates the uploaded content and stores accepted images locally. It does not yet classify images. Successful uploads report `detection_status: "not_configured"`.

| Capability | Status |
| --- | --- |
| Multipart image upload and validation | Implemented |
| Safe local storage of original bytes | Implemented |
| Automated validation, API and storage tests | Implemented |
| Database persistence and migrations | Not implemented in reviewed changes |
| Face detection, preprocessing and model inference | Not integrated into backend |
| Analysis retrieval, model-version and health endpoints | Not implemented in reviewed changes |
| Explanations, forensic results and automated retention | Not integrated |

## 2. Directory structure

```text
backend/
├── main.py                         # FastAPI entry point and HTTP error handling
├── services/
│   ├── image_validation.py         # Upload validation and metadata
│   └── image_storage.py            # Local file creation and deletion
├── tests/
│   ├── test_image_validation.py    # Validation and API integration tests
│   └── test_image_storage.py       # Storage unit tests
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Runtime dependencies plus pytest
├── README.md                       # Setup and usage instructions
├── .gitignore
└── storage/                        # Generated on first valid upload; ignored by Git
```

The main technologies are Python, FastAPI, Pillow, Uvicorn through the FastAPI CLI, and pytest. Storage uses Python's standard library (`pathlib`, `uuid`, `dataclasses`, and `logging`). Use the repository's requirements files for dependency versions.

## 3. Local development

From the repository root (PowerShell):

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
fastapi dev main.py
```

On macOS/Linux, activate the environment using `source .venv/bin/activate` instead. The normal development API URL is `http://127.0.0.1:8000`; interactive API documentation is available at `http://127.0.0.1:8000/docs`.

Run the frontend separately using its own setup instructions. The existing frontend sends a multipart `image` field to the backend's analysis endpoint.

### Configuration

| Setting | Default/current behavior |
| --- | --- |
| `IMAGE_STORAGE_ROOT` | Absolute path to `backend/storage/`, derived from the storage module's location |
| Maximum uploaded file size | 5 MiB (5,242,880 bytes) |
| Maximum width and height | 6,000 pixels each |
| Maximum pixel count | 20,000,000 |
| Allowed CORS origins | `http://localhost:5173`, `http://127.0.0.1:5173` |

Only the storage root is configurable through an environment variable in the reviewed implementation; validation limits and CORS are code-defined. Set the variable before starting the server:

```powershell
$env:IMAGE_STORAGE_ROOT = "C:\private\deepfake-uploads"
fastapi dev main.py
```

The storage service requires an absolute path outside the frontend directory. The default root is independent of the working directory. Custom roots must be privately controlled, outside any publicly served directory, and separately ignored by Git if placed inside the checkout. Invalid root settings are currently detected during storage operations rather than through a dedicated startup check.

## 4. HTTP API

### POST `/api/analyze`

Accepts `multipart/form-data` with a required file field named `image`. For example:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/analyze -F "image=@portrait.png;type=image/png"
```

HTTP 200 example:

```json
{
  "success": true,
  "message": "Image uploaded and validated successfully.",
  "filename": "portrait.png",
  "detection_status": "not_configured"
}
```

The filename is the client-supplied display name, not a storage path. The response contains neither raw image bytes nor the internal storage UUID/reference. It is not a prediction result.

| HTTP status | Meaning | Response detail |
| --- | --- | --- |
| 200 | Accepted and stored | Success object above |
| 400 | Unsupported MIME type, format mismatch, empty or corrupt image | String `detail` |
| 413 | File size or dimension/pixel limit exceeded | String `detail` |
| 422 | Required multipart field missing | FastAPI structured `detail` list |
| 500 | Storage operation failed | `Could not store the uploaded image.` |

The CORS configuration permits POST requests from the two development origins listed above, with any request headers. CORS is not authentication or authorization.

### Request flow

```mermaid
flowchart TD
    A[Multipart image upload] --> B[FastAPI route]
    B --> C[Validate MIME, bytes, format and dimensions]
    C --> D[Verify integrity and decode initial frame]
    D --> E[ValidatedImage]
    E --> F[Save original bytes using UUID filename]
    F --> G[StoredImage metadata]
    G --> H[Existing success response]
    C -->|Invalid input| I[400 or 413]
    D -->|Invalid content| I
    F -->|Storage error| J[Generic 500 and server log]
```

The route is synchronous (`def`), allowing FastAPI to run blocking file reads and Pillow operations in its worker thread pool. This does not guarantee unlimited concurrency. The returned storage metadata is currently discarded by the route; future persistence code must retain it.

## 5. Image validation service

**File:** `services/image_validation.py`

`validate_image(upload: UploadFile) -> ValidatedImage` accepts the FastAPI upload object and returns a dataclass with these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `data` | `bytes` | Original uploaded bytes |
| `image_format` | `str` | Pillow-detected format |
| `content_type` | `str` | Validated declared MIME type |
| `width` | `int` | Initial image width |
| `height` | `int` | Initial image height |

Validation first checks MIME type and reads at most 5 MiB plus one byte, rejecting empty or oversized input. Pillow opens the image, checks detected format against the declared MIME type, and checks dimensions before pixel decoding. It then verifies integrity and reopens the image for full initial-frame decoding (`load()`). Corruption, including PNG checksum errors and truncated JPEGs, is rejected. The size and dimension limits are inclusive.

| Declared MIME type | Accepted detected format(s) | Storage extension |
| --- | --- | --- |
| `image/jpeg` | JPEG, MPO | `.jpg`, `.mpo` respectively |
| `image/png` | PNG | `.png` |
| `image/webp` | WEBP | `.webp` |

The separate MIME type `image/mpo` is not accepted. The client filename and extension do not determine the actual format. MPO and animated PNG/WebP are not fully validated frame by frame: the explicit dimension checks and full decoding apply to the initial frame. A multi-frame inference policy remains to be established.

The service raises FastAPI `HTTPException` for invalid uploads. This is an existing framework dependency; it is not yet a framework-independent validation library. The bounded read is an application-level limit, not a complete HTTP request-body or disk-quota limit.

## 6. Image storage service

**File:** `services/image_storage.py`

```python
storage = ImageStorage(root=absolute_private_path)
stored = storage.save(validated_image)
# stored.image_id: UUID
# stored.reference: str
storage.delete(stored.reference)
```

`ImageStorage` accepts a root path (string or `Path`). `save()` accepts a `ValidatedImage` and returns a frozen `StoredImage` dataclass containing `image_id: UUID` and `reference: str`. The reference is a relative, single-component filename such as `550e8400-e29b-41d4-a716-446655440000.png`.

Storage preserves the original bytes instead of re-encoding the image. The extension comes from the detected-format allowlist, and the filename comes from a server-generated UUIDv4. Client-supplied names cannot select the destination.

Files are created exclusively with `xb`, so a collision fails without overwriting the existing file. Cleanup is attempted only after this operation has successfully created its own file. Short writes and write/close failures are treated as errors; incomplete files are removed on a best-effort basis. Cleanup failures are logged without replacing the original storage error.

`delete(reference)` requires a canonical UUIDv4 filename with an allowed extension. It rejects invalid paths and redirected references, and treats an already missing file as success. It does not verify ownership or authorize a user; callers must establish that the artifact may safely be deleted. Both operations raise `ImageStorageError` for handled storage failures. The HTTP route translates save failures into a generic 500 response while logging internal details.

### Storage limitations

- Exclusive creation is atomic; the complete write is not atomically published or guaranteed durable across crashes. Process termination or failed cleanup may leave partial files.
- Path checks assume the storage root and parent directories are trusted; they are not a defense against every concurrent filesystem manipulation. Directory permission behavior depends on the operating system.
- Successful uploads remain on disk without database records or automatic expiry. Use non-sensitive test images and remove unneeded development files while the server is stopped. Do not commit images or expose the storage directory publicly.
- There is no artifact retrieval API, authentication, storage quota, or automated reconciliation in this milestone.

## 7. Testing

From `backend` with the virtual environment active:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q -ra -p no:cacheprovider
```

`requirements-dev.txt` includes runtime dependencies and `pytest>=8.0,<10`. Tests use FastAPI `TestClient`, Pillow-generated in-memory images, pytest fixtures, parametrization and monkeypatching. Temporary storage directories prevent tests from writing into the application's normal storage root.

Coverage includes valid JPEG/PNG/WebP/MPO uploads, exact byte preservation, MIME mismatch, unsupported content, empty/corrupt/truncated uploads, size and dimension boundaries, missing multipart fields, CORS, response compatibility, hostile client filenames, UUID collisions, partial write cleanup, invalid storage references, idempotent deletion and storage failure responses.

The latest reported Codex run was **41 passed, 1 skipped (2.23 seconds)**. The skipped test checks a symlink pointing outside the storage root; Windows did not grant the required symlink-creation privilege. This is a historical test result, not a fresh run against the branch being committed. Rerun the suite after integrating the code and on an environment that permits symlink creation.

## 8. Future architecture (not implemented)

The proposed next design uses centralized validated settings, a shared SQLAlchemy engine, short-lived sessions, Alembic migrations and separate analysis/model-version records. The current project documents specify PostgreSQL; SQLite has been proposed for a single-server deployment but requires team approval. No database change should be assumed merely from this design discussion.

The planned inference workflow is validation → original storage → audited face crop/preprocessing → prediction → short database transaction → API response. The coordinator must handle confirmed pre-commit failures and clean up only newly created, exclusively owned files. Database rollback does not roll back the filesystem. See the handoff document for decisions, dependencies and verification tasks.
