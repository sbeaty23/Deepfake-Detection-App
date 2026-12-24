import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from config import (
    DEVICE,
    CHECKPOINT_DIR,
    CLASSIFICATION_THRESHOLD,
    NUM_THREADS
)

from dataset_dataAug import create_dataloaders
from model import CustomCNN

torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1)

# Evaluation settings
MODEL_NAME = "best_custom_cnn_v7.2.pth"
THRESHOLD = CLASSIFICATION_THRESHOLD
SPLIT = "test_heldout"  # Change to "test" for final testing

# Load datasets
_, val_loader, test_loader, test_loader_heldout = create_dataloaders()

if SPLIT == "val":
    loader = val_loader
elif SPLIT == "test":
    loader = test_loader
elif SPLIT == "test_heldout":
    loader = test_loader_heldout
else:
    raise ValueError("Invalid dataset split.")

# Load trained model
model = CustomCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        CHECKPOINT_DIR / MODEL_NAME,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

all_labels = []
all_predictions = []
all_probabilities = []

# Evaluate model
with torch.inference_mode():
    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        fake_probabilities = probabilities[:, 1]

        predictions = (
            fake_probabilities >= THRESHOLD
        ).long()

        all_labels.extend(labels.cpu().numpy())

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            fake_probabilities.cpu().numpy()
        )

# Convert to NumPy arrays
all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)
all_probabilities = np.array(all_probabilities)

# Calculate metrics
accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels, all_predictions, zero_division=0
)

recall = recall_score(
    all_labels, all_predictions, zero_division=0
)

f1 = f1_score(
    all_labels, all_predictions, zero_division=0
)

auc = roc_auc_score(
    all_labels, all_probabilities
)

tn, fp, fn, tp = confusion_matrix(
    all_labels, all_predictions, labels=[0, 1]
).ravel()

fpr = fp / (fp + tn)

# Display results
print("\n========== MODEL EVALUATION ==========")
print(f"Model:           {MODEL_NAME}")
print(f"Dataset:         {SPLIT}")
print(f"Threshold:       {THRESHOLD:.2f}")
print(f"Total Images:    {len(all_labels)}")

print("\n========== PERFORMANCE ==========")
print(f"Accuracy:        {accuracy:.4f}")
print(f"Precision:       {precision:.4f}")
print(f"Recall:          {recall:.4f}")
print(f"F1 Score:        {f1:.4f}")
print(f"ROC-AUC:         {auc:.4f}")
print(f"False Pos. Rate: {fpr:.4f}")

print("\n========== CONFUSION MATRIX ==========")
print(f"True Negatives:  {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives:  {tp}")