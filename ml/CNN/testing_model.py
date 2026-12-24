
import torch

from model import CustomCNN
from config import DEVICE, BATCH_SIZE, IMAGE_SIZE


# Create the CNN
model = CustomCNN().to(DEVICE)

# Create a fake batch of 32 RGB images
dummy_images = torch.randn(
    BATCH_SIZE,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE
).to(DEVICE)

# Pass images through the CNN
outputs = model(dummy_images)

print("Input shape:", dummy_images.shape)
print("Output shape:", outputs.shape)

print("\nModel output:")
print(outputs)

# Count model parameters
total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("\nTotal parameters:", total_parameters)
