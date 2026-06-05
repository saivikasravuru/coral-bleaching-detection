import torch
import torch.nn as nn
from torchvision import models

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):

        b, c, _, _ = x.size()

        y = x.mean(dim=(2, 3)) 

        y = self.fc1(y)
        y = torch.relu(y)
        y = self.fc2(y)
        y = torch.sigmoid(y)

        y = y.view(b, c, 1, 1)
        return x * y

class EfficientNetWithAttention(nn.Module):
    def __init__(self, num_classes=2):
        super(EfficientNetWithAttention, self).__init__()

        self.backbone = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )

        in_features = self.backbone.classifier[1].in_features

        self.backbone.classifier = nn.Identity()

        self.attention = SEBlock(in_features)

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.attention(x.unsqueeze(-1).unsqueeze(-1))
        x = x.squeeze(-1).squeeze(-1)

        x = self.classifier(x)
        return x

if __name__ == "__main__":
    model = EfficientNetWithAttention(num_classes=2)
    x = torch.randn(1, 3, 224, 224)
    y = model(x)
    print("Output shape:", y.shape)
