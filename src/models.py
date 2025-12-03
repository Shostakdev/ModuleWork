import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from src import config


# --- Stage 2: Baseline Custom CNN ---
class CustomCNN(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES):
        super(CustomCNN, self).__init__()

        # Feature Extractor Blocks
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)

        # Flatten Dimension Calculation: 150 -> 75 -> 37 -> 18
        self.flatten_dim = 128 * 18 * 18

        # Classifier Head
        self.fc1 = nn.Linear(self.flatten_dim, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# --- Stage 3/4: Transfer Learning (ResNet18) ---
def get_resnet_model(num_classes=config.NUM_CLASSES, pretrained=True):
    """Initializes ResNet18 with a custom classification head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # Freeze backbone weights
    if pretrained:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully connected layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model


# --- Stage 5: Autoencoder ---
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(5, 5)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 32, 5, stride=5),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 2, stride=2),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x