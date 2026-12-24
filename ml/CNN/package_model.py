import torch
from config import CHECKPOINT_DIR, IMAGE_SIZE

# Load existing trained weights
weights = torch.load(
    CHECKPOINT_DIR / "best_custom_cnn_v7.2.pth",
    map_location="cpu",
    weights_only=True
)

# Package model and configuration
checkpoint = {
    "model_state_dict": weights,
    "model_version": "V7.2",
    "classification_threshold": 0.55,
    "image_size": IMAGE_SIZE,
    "num_classes": 2,
    "class_names": {
        0: "Real",
        1: "Fake"
    },
    "normalization_mean": [0.5, 0.5, 0.5],
    "normalization_std": [0.5, 0.5, 0.5]
}

# Save packaged model
torch.save(
    checkpoint,
    CHECKPOINT_DIR / "custom_cnn_v7.2_packaged.pth"
)

print("Model successfully packaged!")