# Backend development handoff

**Project:** Deepfake Detection App  
**Handoff scope:** Image-validation integration baseline through the subsequent safe local storage milestone, as documented in December 2026.

See [Backend documentation](BACKEND_DOCUMENTATION.md) for current setup, API contracts, service interfaces and test instructions.

## 1. Status at handoff

The backend accepts, validates and stores photographs. It is ready to serve as the input/storage foundation for later database and inference integration, subject to local verification. It is not a completed deepfake detection pipeline. The success response still says `detection_status: "not_configured"`.

The baseline for this handoff is the **first Codex implementation (Milestone 1: integrating image validation)**, not the earlier duplicated validation route. The subsequent reviewed implementation (Milestone 2: safe local file storage) is the main change relative to that baseline. Later SQLAlchemy and database lessons established design proposals, not implemented code.

Evidence: the first exported diff (`codex-phase2-task1-diff.txt`), the later cumulative diff (`codex-diff.txt`), and the accompanying Codex test summaries. A read-only check of the remote `backend` branch on December 29, 2026 showed the earlier backend files, without the new storage service or tests. The reviewed local diffs are therefore the authoritative scope of this handoff; their commit/push status and any newer local work must be checked by the developer before relying on this document.

## 2. Baseline established by Milestone 1

The first Codex task replaced duplicated validation in `main.py` with a call to the existing `validate_image()` service. It changed the route to a synchronous handler to match blocking file reads and Pillow processing, retained the existing multipart request and success response, and preserved JPEG/MPO/PNG/WebP compatibility while enforcing MIME/content matching.

The baseline also activated existing file-size, dimension and pixel-count checks, retained integrity verification and full initial-frame decoding, and handled Pillow PNG checksum `SyntaxError` as invalid content. It introduced `requirements-dev.txt`, validation/API tests, README documentation and pytest cache ignore rules. The validated object was discarded after validation; no permanent image storage existed in this baseline.

Codex reported **31 tests passed in 1.46 seconds** for Milestone 1. This is a historical result, not an independently reproduced run.

## 3. Changes since that baseline: Milestone 2

| Path | Change relative to Milestone 1 |
| --- | --- |
| `backend/main.py` | Retains the validated object, calls the storage service, reads `IMAGE_STORAGE_ROOT`, logs storage failures and returns generic HTTP 500 on a handled storage error. |
| `backend/services/image_storage.py` | New local storage service, UUID-based references, exclusive creation, error handling and safe-reference deletion. |
| `backend/tests/test_image_storage.py` | New storage tests for path configuration, portability, collision handling, write-failure cleanup and deletion. |
| `backend/tests/test_image_validation.py` | Existing API tests now isolate storage in temporary directories and verify saved bytes; adds hostile-filename and storage-failure coverage. |
| `backend/.gitignore` | Adds `/storage/` to ignore generated uploads. |
| `backend/README.md` | Documents storage setup, behavior, errors, limitations and updated tests. |
| `backend/services/image_validation.py` | No new validation behavior identified beyond the Milestone 1 changes. |
| `backend/requirements-dev.txt` | Retained from Milestone 1; no new storage dependency required. |

The cumulative diff includes changes from both milestones. Do not interpret all lines of that diff as new Milestone 2 work.

### Key implementation contracts to preserve

- `validate_image(upload)` returns `ValidatedImage(data, image_format, content_type, width, height)`. It must run before any permanent file is saved.
- `ImageStorage.save(validated_image)` returns `StoredImage(image_id, reference)` only after the file closes successfully. The original bytes and format-derived extension are preserved.
- `ImageStorage.delete(reference)` is idempotent for missing files and checks reference format and path redirection. It does not decide whether another analysis still needs the image.
- UUID generation plus exclusive creation prevent accidental filename overwrite. Do not combine creation failure and post-creation cleanup into one unconditional `unlink()` handler: a UUID collision could otherwise delete a pre-existing file.
- The route currently discards the returned `StoredImage`. Capture it during the next integration step so the analysis can retain its image UUID and relative reference.
- Keep the `image` multipart field, existing response fields and error handling compatible with the frontend until an agreed API contract change is made. Do not expose absolute filesystem paths or uploaded bytes in normal responses.

## 4. Verification and known issues

Latest Codex test command (from `backend`):

```powershell
python -m pytest tests -q -ra -p no:cacheprovider
```

Reported result: **41 passed, 1 skipped in 2.23 seconds**. The skip concerns symlink creation on Windows due to insufficient privilege; traversal and absolute-reference rejection tests passed. Codex also reported that `git diff --check` passed and the default storage directory was not created by the suite. Neither this handoff nor the teaching review independently reran the tests.

| Issue / limitation | Recommended action |
| --- | --- |
| Multi-frame MPO, animated PNG and WebP | Decide whether to reject, process a selected frame or validate all frames before inference. Current validation is initial-frame focused. |
| Successful uploads have no DB record or retention | Use test images only, clean up development storage manually, implement persistence and retention before broader deployment. |
| Invalid storage root detected during request | Add startup settings/root validation and meaningful readiness checks. |
| Crash or failed cleanup may leave partial files | Preserve ownership-aware cleanup; consider reconciliation and atomic publication when required. |
| Symlink test skipped | Run on an environment with symlink permission. |
| Additional failure paths | Consider explicit short-write, close-failure and cleanup-failure tests. |
| Incoming request size and resource exhaustion | Add appropriate request-body limits and storage quotas for deployment. |
| Fresh dependency installation and frontend smoke test | Reproduce in a clean environment; verify browser upload and error handling. |

## 5. Next implementation priorities

The original project plan places validated upload/storage, migrations and temporary inference in Phase 2; real model orchestration and persistent retrieval belong to Phase 3. The two reviewed milestones cover upload validation and local storage only. If the team has advanced to the next phase, remaining prerequisites still need to be completed or verified.

### A. Database and configuration foundation

1. Confirm the team's database-engine decision. The project plan and deliverables specify PostgreSQL; SQLite is a proposed simplification, not an approved or implemented replacement established by the reviewed diffs.
2. Add centralized settings for database connectivity, storage and later model configuration. Keep machine-specific paths and secrets out of committed code; use a safe example environment file if introducing dotenv configuration.
3. Add SQLAlchemy 2.x ORM models, a shared engine/session factory, and Alembic initial migrations. Verify schema creation on an empty database and migration behavior on an existing database. If SQLite is selected, enable foreign keys on every relevant connection and use a consistent UTC timestamp convention.
4. Create and test the persistence interface. Use short-lived sessions, bound parameters, database constraints and explicit transaction boundaries. Test failed flushes, rollback, committed retrieval and session cleanup.
5. Add a health/readiness endpoint and verify connectivity and schema status rather than assuming engine construction proves readiness.

### Agreed design preferences from backend planning (not implemented)

The student selected a two-table schema for simplicity and separate analysis/image UUIDs so one image can be analyzed with different models. The following is a preliminary logical design, not a final migration specification.

| Entity | Proposed attributes |
| --- | --- |
| `model_versions` | ID, architecture, version, checkpoint hash, UTC creation timestamp |
| `analyses` | Independent analysis UUID, image UUID, model-version FK, nullable original/crop references, label, synthetic score, processing time, UTC creation timestamp, optional image-deletion timestamp |

Create a new model-version record when trained weights or inference-defining behavior changes; do not overwrite historical model identity. A composite architecture/version uniqueness constraint and restrictive model deletion policy were proposed. Image UUID must not be unique in the analysis table if multiple analyses can reference one stored photograph. Keep classification results after image expiry; clear the relevant file references while retaining image identity. Use a score-range constraint (0 to 1), valid label constraint and nonnegative processing time, in addition to application validation.

The exact analysis status, preprocessing metadata, artifact columns, indexes, timestamp representation and migration sequence remain open. With shared images, deleting a single analysis must not delete a file that another analysis still requires. A separate image/artifact table can be considered later if shared-resource management becomes complex.

### B. Temporary inference and API contract

Implement an explicit temporary inference interface to exercise the full persistence flow before integrating a trained checkpoint. Clearly label stub results and model version as temporary; never present them as real deepfake predictions. Agree on response schemas and errors with the frontend. The project plan calls for analysis ID, status, label, score/probability, model version, processing time and explanation references where available. Preserve compatibility or coordinate the frontend change in the same integration.

### C. Real face preprocessing and inference

Coordinate with the forensics/data and ML developers. Obtain their audited face-crop/preprocessing implementation, detector configuration and checkpoint, model architecture and class mapping, tensor transforms, expected reference outputs, version identifiers and checksums. Confirm orientation, coordinate conventions, crop selection, multiple/no-face behavior and input format/frame policy. Do not assume a demo model is the trained portrait classifier.

Load the actual model during application initialization, verify compatibility and readiness, and use inference/evaluation mode. Keep model-specific transforms consistent with training. Ensure shared detector/model state is safe under concurrent requests. Distinguish raw synthetic scores from calibrated probabilities until calibration is implemented.

### D. Orchestration, retrieval and later features

The target analysis workflow is:

```mermaid
flowchart TD
    A[Validate upload] --> B[Store original and retain metadata]
    B --> C[Face crop and preprocessing]
    C --> D[Run model and validate output]
    D --> E[Short DB transaction: analysis and references]
    E --> F[Commit and close session]
    F --> G[Return response]
    C -->|Failure| H[Coordinator handles cleanup]
    D -->|Failure| H
    E -->|Confirmed rollback| H
```

This is a proposed flow. Keep expensive inference outside the database write transaction. The coordinating service owns workflow failure recovery; the persistence service owns transaction handling; the storage service owns physical file operations. Return a success response only after confirmed commit. On a confirmed pre-commit failure, attempt to remove only artifacts created and exclusively owned by that request. If commit outcome is uncertain, reconcile before deleting files. Log cleanup failures with sufficient private reference information for retry/manual cleanup; do not mask the original error.

Add the planned `GET /api/analysis/{id}` and `GET /api/model/version` endpoints and test retrieval after restart. Later add heatmap/forensics retrieval, calibration, retention and deployment hardening according to the project plan. Design access control for private image artifacts; UUIDs alone are not authorization.

## 6. Handoff acceptance checklist

- [ ] Confirm the local branch contains both reviewed Codex milestones and identify any newer changes.
- [ ] Reproduce the backend tests in a clean environment; investigate any new failures or skips.
- [ ] Start the backend and frontend, upload supported and invalid files, and verify the expected response and storage behavior.
- [ ] Confirm generated uploads, environment files and future database files are excluded from commits.
- [ ] Confirm database selection, schema fields, and the next milestone's scope with the team.
- [ ] Obtain preprocessing and model artifacts from their responsible developers before claiming real inference works.
- [ ] Update this handoff when implementation progresses beyond the reviewed validation/storage snapshot.

## 7. Scope and source notes

This handoff records the reviewed source diffs and reported tests; it does not attest that the local changes have been committed, merged or deployed. The database, migration, inference and retention designs above are future work unless separately verified in the actual working tree. Consult the project's comprehensive plan and deliverables for formal phase requirements. No source code, Git branch, or commit was modified to prepare this document.
