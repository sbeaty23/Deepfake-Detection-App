
import torch
import torch.nn as nn


class CustomCNN(nn.Module):

    def __init__(self):

        super(CustomCNN, self).__init__()

        # =================================
        # CONVOLUTIONAL LAYERS
        # =================================

        self.features = nn.Sequential(

            # Block 1: 3 -> 32 channels
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 2: 32 -> 64 channels
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 3: 64 -> 128 channels
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 4: 128 -> 256 channels
            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # =================================
        # CLASSIFIER
        # =================================

        self.classifier = nn.Sequential(

            # Reduce each feature map to one value
            nn.AdaptiveAvgPool2d((1, 1)),

            # Flatten into a vector
            nn.Flatten(),

            # Predict two classes: real and fake
            nn.Linear(256, 2)
        )


    def forward(self, x):

        # Extract image features
        x = self.features(x)

        # Classify the extracted features
        x = self.classifier(x)

        return x
