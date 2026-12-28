
from pathlib import Path
import torch

# ==========================================
# PROJECT PATHS
# ==========================================

# Root directory of the project
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dataset directory
DATA_DIR = PROJECT_DIR / "development"
DATA_DIR_HELDOUT = PROJECT_DIR / 'heldout'

# CSV files
TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"
TEST_HELDOUT_CSV = DATA_DIR_HELDOUT / "test_heldout.csv"

# Where trained models will be saved
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"


# ==========================================
# MODEL SETTINGS
# ==========================================

#IMAGE_SIZE = 128
IMAGE_SIZE = 160
#BATCH_SIZE = 32
BATCH_SIZE = 64
LEARNING_RATE = 0.0003
EPOCHS = 30
PATIENCE = 4
NUM_THREADS = 8
CLASSIFICATION_THRESHOLD = 0.55


NUM_CLASSES = 2

# Label mapping
CLASS_NAMES = {
    0: "Real",
    1: "Fake"
}


# ==========================================
# REPRODUCIBILITY
# ==========================================

SEED = 42


# ==========================================
# DEVICE
# ==========================================

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# Create checkpoint directory if it doesn't exist
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATA_DIR)
print("Using device:", DEVICE)
