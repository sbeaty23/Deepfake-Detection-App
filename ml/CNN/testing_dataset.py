
from dataset import create_dataloaders

# Load all three datasets
train_loader, val_loader, test_loader = create_dataloaders()

print("Dataset sizes:")
print("Training:", len(train_loader.dataset))
print("Validation:", len(val_loader.dataset))
print("Testing:", len(test_loader.dataset))


# Retrieve one batch of training images
images, labels = next(iter(train_loader))

print("\nFirst training batch:")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)

print("\nFirst 10 labels:")
print(labels[:10])

print("\nPixel value range:")
print("Minimum:", images.min().item())
print("Maximum:", images.max().item())
