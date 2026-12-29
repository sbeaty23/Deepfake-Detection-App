## Prerequisites

Python 3.10 or newer,
Node.js and npm

# Backend Setup

Install the backend dependencies in a virtual environment:

How to set up a virtual Environment (Only do this once)
> python -m venv .venv


On Windows (how to activate)
>.venv\Scripts\Activate.ps1


On Mac
> source .venv/bin/activate

How to run:
> cd backend


> pip install -r requirements.txt

Start the API:

> fastapi dev main.py

The API should run at http://127.0.0.1:8000.

Interactive API documentation is available at http://127.0.0.1:8000/docs.

# Running the Application

Keep both the frontend and backend running in separate terminals.

The React frontend sends uploaded images to the FastAPI backend. The backend
validates and stores accepted uploads locally. AI-generated image detection
still requires a detection model.

## Image upload API

Send `POST /api/analyze` with a multipart file field named `image`. A successful
request keeps the existing response shape:

```json
{
  "success": true,
  "message": "Image uploaded and validated successfully.",
  "filename": "portrait.png",
  "detection_status": "not_configured"
}
```

The API keeps the stored bytes, identifier, and filesystem reference internal.
CORS allows POST requests from
`http://localhost:5173` and `http://127.0.0.1:5173`, with any request headers.

The endpoint delegates validation to `services/image_validation.py` and storage
to `services/image_storage.py`. Its synchronous `def` handler runs in FastAPI's
worker thread pool, which keeps file I/O and Pillow processing off the event loop.

The request flow is:

1. FastAPI parses the multipart upload and requires the `image` field.
2. `validate_image()` checks the declared MIME type and reads at most 5 MiB plus
   one byte. Empty files and files above 5 MiB (5,242,880 bytes) are rejected.
3. Pillow inspects the detected format and dimensions before decoding pixels.
   Width and height must each be at most 6,000 pixels, and total pixels must be
   at most 20,000,000. These limits are inclusive.
4. The service verifies integrity, reopens the image, and fully decodes its
   initial frame. Corrupt or undecodable images are rejected, including PNG
   checksum failures that Pillow reports as `SyntaxError`.
5. The service returns the existing `ValidatedImage` dataclass containing bytes,
   detected format, MIME type, width and height.
6. The endpoint passes that object to `ImageStorage.save()`. Storage writes the
   original bytes and closes the file before the endpoint returns success.

Invalid type, format mismatch, empty uploads, and corrupt content return HTTP 400.
File size or dimension violations return HTTP 413. A missing `image` field
returns FastAPI's HTTP 422 response with a structured `detail` list. Storage
failures return HTTP 500 with `Could not store the uploaded image.` in `detail`.
The backend logs filesystem error details for development diagnosis.

### Format compatibility and open policy

| Declared MIME type | Accepted detected formats |
| --- | --- |
| `image/jpeg` | JPEG, MPO |
| `image/png` | PNG |
| `image/webp` | WEBP |

The previous endpoint allowed JPEG, MPO, PNG and WEBP without matching the
detected format to the MIME type. The reusable service already enforced that
match and supported WebP, but rejected MPO. This integration retains WebP and
preserves MPO acceptance under `image/jpeg`; it now rejects mismatches such as
PNG content declared as JPEG. The separate `image/mpo` MIME type remains
unsupported, matching the previous endpoint. Filenames/extensions are not used
to detect image format.

**Open policy decision:** whether to explicitly support multi-frame MPO in the
future detection pipeline, validate every frame, or deliberately reject it.
Currently, dimension checks and full decoding apply to the initial frame only;
the same frame limitation applies to animated PNG/WebP. The suite generates a
real two-frame MPO to ensure the integration does not silently drop existing
upload support. No inference or frame-selection policy is introduced here.

## Local image storage

The default storage root is `backend/storage/`, located relative to the backend
source. The storage service creates it on the first valid upload. Each image is
stored directly under that root as `<uuidv4>.<extension>`, with `.jpg` for JPEG,
`.png` for PNG, `.webp` for WebP, and `.mpo` for MPO. The configured root must be
outside the frontend directory. Git ignores the default storage directory.

Set `IMAGE_STORAGE_ROOT` to an absolute path in the backend process environment
before starting FastAPI to use a different directory. In PowerShell, set it in
the terminal that will run the server.

```powershell
$env:IMAGE_STORAGE_ROOT = "C:\path\to\private\uploads"
```

If a custom root is inside the checkout, add a local Git ignore rule for that
directory. Keep the root and its parent directories under trusted control and
outside any directories served by other web servers.

`ImageStorage(root=...)` also accepts a directory directly for use in tests or
other backend code. `save(validated_image)` returns a `StoredImage` with a UUID
and a relative filename in `reference`. `delete(reference)` validates that
format, checks that the path stays under the root, and treats an already missing
file as success. Both operations report storage errors as `ImageStorageError`.

Exclusive file creation prevents overwrites if a generated filename already
exists. That request fails and the existing file stays intact. After a write or
close failure, storage attempts to remove the file it created. A failed cleanup
is logged, and the original write failure is still reported.

Only creation is atomic. A reader with filesystem access can see the file while
it is being written, and closing the file does not guarantee durability across
a system crash. A process crash or a cleanup failure can leave incomplete files.
Successful uploads also remain on disk. This milestone has no database records
or automated retention, so remove unneeded files manually while the development
backend is stopped.

## Backend tests

From `backend`, with a working virtual environment activated:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

`requirements-dev.txt` includes the runtime requirements and pytest (version 8
or 9). FastAPI's `TestClient` exercises the API in process using the HTTP client
dependencies from the runtime requirements.

The suite uses pytest fixtures (reusable test setup), parametrization (one test
with multiple inputs), and `monkeypatch` (temporary replacement during a test).
Pillow generates real uploads in memory using `BytesIO`, and pytest's `tmp_path`
isolates stored files from the application's default directory. Tests cover
validation limits and error responses, CORS, API response compatibility, exact
byte preservation for JPEG, PNG, WebP, and MPO, and storage behavior under
filename collisions, invalid references, and simulated filesystem failures.

