import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from config import DEVICE, CHECKPOINT_DIR, NUM_THREADS
from dataset import create_dataloaders
from model import CustomCNN

torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1)

# Load validation dataset
_, val_loader, _ = create_dataloaders()

# Load trained model
model = CustomCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        CHECKPOINT_DIR / "best_custom_cnn_v7.2.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("Model loaded successfully!")
print("Using device:", DEVICE)

all_labels = []
all_probabilities = []

# Generate predictions once
with torch.no_grad():
    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        fake_probabilities = probabilities[:, 1]

        all_probabilities.extend(
            fake_probabilities.cpu().numpy()
        )

        all_labels.extend(labels.cpu().numpy())

all_labels = np.array(all_labels)
all_probabilities = np.array(all_probabilities)

# Test different classification thresholds
thresholds = np.linspace(0.05, 0.95, 91)

results = []

for threshold in thresholds:

    predictions = (
        all_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(all_labels, predictions)

    precision = precision_score(
        all_labels, predictions, zero_division=0
    )

    recall = recall_score(
        all_labels, predictions, zero_division=0
    )

    f1 = f1_score(
        all_labels, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        all_labels, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "False Positive Rate": fp / (fp + tn),
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    })

# Convert results to DataFrame
results_df = pd.DataFrame(results)

# Find best thresholds
best_f1 = results_df.loc[
    results_df["F1"].idxmax()
]

best_accuracy = results_df.loc[
    results_df["Accuracy"].idxmax()
]

default_threshold = results_df.loc[
    np.isclose(results_df["Threshold"], 0.5)
].iloc[0]

roc_auc = roc_auc_score(
    all_labels, all_probabilities
)

print("\nDefault Threshold (0.50):")
print(default_threshold.to_string())

print("\nBest Threshold by F1 Score:")
print(best_f1.to_string())

print("\nBest Threshold by Accuracy:")
print(best_accuracy.to_string())

print(f"\nROC-AUC: {roc_auc:.4f}")

print("\nTop 10 Thresholds by F1 Score:")
print(
    results_df.sort_values(
        by="F1", ascending=False
    ).head(10).to_string(index=False)
)

# Save results
results_df.to_csv(
    CHECKPOINT_DIR / "threshold_results_v7.2.csv",
    index=False
)

print("\nThreshold tuning complete!")





import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["Accuracy"],
    label="Accuracy"
)

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1"],
    label="F1 Score"
)

plt.axvline(
    x=0.5,
    linestyle="--",
    label="Default Threshold"
)

plt.axvline(
    x=best_f1["Threshold"],
    linestyle=":",
    label="Best F1 Threshold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Custom CNN V3 - Classification Threshold Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    CHECKPOINT_DIR / "threshold_analysis_v7.2.png",
    dpi=300
)

plt.show()