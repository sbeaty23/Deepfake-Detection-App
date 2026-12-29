import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from services.image_validation import ValidatedImage

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_STORAGE_ROOT = BACKEND_DIR / "storage"
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "MPO": ".mpo"}

logger = logging.getLogger(__name__)


class ImageStorageError(Exception):
    """An image could not be stored or deleted safely."""


@dataclass(frozen=True)
class StoredImage:
    image_id: UUID
    reference: str


class ImageStorage:
    def __init__(self, root: str | Path = DEFAULT_STORAGE_ROOT):
        self.root = Path(root)

    def save(self, image: ValidatedImage) -> StoredImage:
        """Write the original bytes and return metadata after the file closes."""
        try:
            extension = EXTENSIONS[image.image_format]
        except KeyError as exc:
            raise ImageStorageError("Unsupported storage format.") from exc

        image_id = uuid4()
        reference = f"{image_id}{extension}"
        path = self._artifact_path(reference)

        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            output = path.open("xb")
        except OSError as exc:
            raise ImageStorageError("Could not create the image file.") from exc

        # Cleanup starts only after exclusive creation succeeds.
        try:
            with output as file:
                if file.write(image.data) != len(image.data):
                    raise OSError("Incomplete image write.")
        except OSError as exc:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove an incomplete image file.")
            raise ImageStorageError("Could not write the image file.") from exc

        return StoredImage(image_id=image_id, reference=reference)

    def delete(self, reference: str) -> None:
        """Remove an artifact by reference. A missing artifact is harmless."""
        name, _, extension = reference.partition(".")
        try:
            image_id = UUID(name)
        except ValueError as exc:
            raise ImageStorageError("Invalid image storage reference.") from exc
        if (
            image_id.version != 4
            or str(image_id) != name
            or f".{extension}" not in EXTENSIONS.values()
        ):
            raise ImageStorageError("Invalid image storage reference.")

        path = self._artifact_path(reference)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise ImageStorageError("Could not delete the image file.") from exc

    def _artifact_path(self, reference: str) -> Path:
        # The caller supplies a generated or validated single-component reference.
        if not self.root.is_absolute():
            raise ImageStorageError("The image storage root must be an absolute path.")
        try:
            root = self.root.resolve()
            if (
                self.root.is_relative_to(FRONTEND_DIR)
                or root.is_relative_to(FRONTEND_DIR.resolve())
            ):
                raise ImageStorageError("The image storage root must be outside the frontend.")
            path = root / reference
            if path.resolve() != path:
                raise ImageStorageError("The image storage reference redirects to another path.")
        except (OSError, RuntimeError, ValueError) as exc:
            raise ImageStorageError("Could not resolve the image storage path.") from exc
        return path
