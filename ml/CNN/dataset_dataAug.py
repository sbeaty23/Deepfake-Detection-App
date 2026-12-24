
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import (
    DATA_DIR,
    DATA_DIR_HELDOUT,
    TRAIN_CSV,
    VAL_CSV,
    TEST_CSV,
    TEST_HELDOUT_CSV,
    IMAGE_SIZE,
    BATCH_SIZE
)


# ==========================================
# 1. IMAGE TRANSFORMATIONS
# ==========================================

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==========================================
# 2. CUSTOM DATASET CLASS
# ==========================================

class DeepfakeDataset(Dataset):

    def __init__(self, csv_file, data_dir, transform=None):

        self.data = pd.read_csv(csv_file)

        self.data_dir = Path(data_dir)

        self.transform = transform

        # Verify required CSV columns
        required_columns = {"image_path", "label"}

        if not required_columns.issubset(self.data.columns):
            raise ValueError(
                "CSV must contain image_path and label columns."
            )

        # Verify labels
        if not set(self.data["label"].unique()).issubset({0, 1}):
            raise ValueError("Labels must be 0 (real) or 1 (fake).")

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        # Locate image using its relative path
        image_path = self.data_dir / row["image_path"]

        # Load image as RGB
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Resize and normalize
        if self.transform:
            image = self.transform(image)

        # Get label
        label = int(row["label"])

        return image, torch.tensor(label, dtype=torch.long)


# ==========================================
# 3. CREATE DATALOADERS
# ==========================================

def create_dataloaders():

    # Create datasets
    train_dataset = DeepfakeDataset(
        TRAIN_CSV,
        DATA_DIR,
        train_transforms
    )

    val_dataset = DeepfakeDataset(
        VAL_CSV,
        DATA_DIR,
        eval_transforms
    )

    test_dataset = DeepfakeDataset(
        TEST_CSV,
        DATA_DIR,
        eval_transforms
    )

    test_dataset_heldout = DeepfakeDataset(
        TEST_HELDOUT_CSV,
        DATA_DIR_HELDOUT,
        eval_transforms
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader_heldout = DataLoader(
        test_dataset_heldout,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader, test_loader_heldout
