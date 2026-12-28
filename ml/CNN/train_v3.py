
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from config import (
    DEVICE,
    LEARNING_RATE,
    EPOCHS,
    SEED,
    CHECKPOINT_DIR,
    PATIENCE,
    NUM_THREADS,
    CLASSIFICATION_THRESHOLD
)

from dataset_dataAug import create_dataloaders
from model import CustomCNN


#########
torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1)
#########


# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. LOAD DATA
# ==========================================

train_loader, val_loader, _ = create_dataloaders()

print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))


# ==========================================
# 3. INITIALIZE MODEL
# ==========================================

model = CustomCNN().to(DEVICE)

print("\nModel initialized!")
print("Using device:", DEVICE)


# ==========================================
# 4. LOSS FUNCTION AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    #####
    weight_decay=1e-4
    #####
)


##########
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1,
    ######
    min_lr=1e-6
    ######
)


##########

# ==========================================
# 5. TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss using raw logits
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    average_loss = total_loss / len(loader.dataset)

    return average_loss


# ==========================================
# 6. VALIDATION FUNCTION
# ==========================================

def validate(model, loader):

    model.eval()

    total_loss = 0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Forward propagation
            outputs = model(images)

            # Calculate validation loss
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            # Convert logits into probabilities
            #probabilities = torch.softmax(outputs, dim=1)

            probabilities = torch.softmax(outputs, dim=1)
            fake_probabilities = probabilities[:, 1]
            
            predictions = (fake_probabilities >= CLASSIFICATION_THRESHOLD).long()

            # Select the class with the highest probability
            #predictions = torch.argmax(probabilities, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

            # Probability of the fake class (label 1)
            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    # Calculate average validation loss
    average_loss = total_loss / len(loader.dataset)

    # Calculate evaluation metrics
    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    # Calculate ROC-AUC when both classes are present
    if len(set(all_labels)) == 2:
        auc = roc_auc_score(all_labels, all_probabilities)
    else:
        auc = float("nan")

    return average_loss, accuracy, precision, recall, f1, auc


# ==========================================
# 7. TRAINING LOOP
# ==========================================


########
best_val_loss = float("inf")
patience = 5
epochs_without_improvement = 0
########





history = []

for epoch in range(EPOCHS):

    # Train for one epoch
    train_loss = train_one_epoch(model, train_loader)

    # Evaluate using validation data
    val_loss, val_acc, val_precision, val_recall, val_f1, val_auc = (
        validate(model, val_loader)
    )

    #########
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.8f}")

    scheduler.step(val_loss)
    ##########



    # Display results
    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss:   {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Accuracy:        {val_acc:.4f}")
    print(f"Precision:       {val_precision:.4f}")
    print(f"Recall:          {val_recall:.4f}")
    print(f"F1 Score:        {val_f1:.4f}")
    print(f"ROC-AUC:         {val_auc:.4f}")

    # Store results for later analysis
    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "accuracy": val_acc,
        "precision": val_precision,
        "recall": val_recall,
        "f1": val_f1,
        "roc_auc": val_auc
    })

    # Save checkpoint when validation loss improves

    ############
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "best_custom_cnn.pth"
        )

        print("New best model saved!")

    else:
        epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered!")
            break
    #############






# ==========================================
# 8. SAVE TRAINING HISTORY
# ==========================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    CHECKPOINT_DIR / "training_history.csv",
    index=False
)

print("\nTraining complete!")

print("Best validation loss:", round(best_val_loss, 4))

print(
    "Model saved to:",
    CHECKPOINT_DIR / "best_custom_cnn.pth"
)
