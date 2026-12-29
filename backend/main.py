import logging
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from services.image_storage import DEFAULT_STORAGE_ROOT, ImageStorage, ImageStorageError
from services.image_validation import validate_image

logger = logging.getLogger(__name__)
image_storage = ImageStorage(os.getenv("IMAGE_STORAGE_ROOT") or DEFAULT_STORAGE_ROOT)

app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173",
                   "http://127.0.0.1:5173"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


@app.post("/api/analyze")
def analyze_image(image: UploadFile = File(...)):
    # Validation and storage run in FastAPI's worker thread pool.
    validated_image = validate_image(image)
    try:
        image_storage.save(validated_image)
    except ImageStorageError as exc:
        logger.exception("Image storage failed.")
        raise HTTPException(status_code=500, detail="Could not store the uploaded image.") from exc

    # TODO: the AI-image detection model should be here.

    return {
        "success": True,
        "message": "Image uploaded and validated successfully.",
        "filename": image.filename,
        "detection_status": "not_configured",
    }
