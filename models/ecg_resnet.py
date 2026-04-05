 """
Compact 1D Residual CNN for ECG arrhythmia classification.

Architecture:
    Conv Stem → 3 Residual Blocks → Global Average Pooling → Classifier
    Input: (batch, 1, 187) — single-lead ECG heartbeat
    Output: (batch, 5) — 5 AAMI arrhythmia classes (N, S, V, F, Q)
    Parameters: ~135K — suitable for edge devices
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    1D Residual block with two convolutional layers and a skip connection.
    Uses 1x1 convolution for channel projection when in_channels != out_channels.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super(ResidualBlock, self).__init__()

        padding = kernel_size // 2  # Same padding

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(kernel_size=2)

        # Projection shortcut when channel dimensions differ
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity  # Residual connection
        out = self.relu(out)
        out = self.pool(out)

        return out


class ECGResNet(nn.Module):
    """
    Compact 1D ResNet for ECG arrhythmia classification.

    Architecture:
        - Conv Stem: Conv1d(1→32, k=7) → BN → ReLU
        - ResBlock 1: 32→32, k=5
        - ResBlock 2: 32→64, k=5
        - ResBlock 3: 64→128, k=3
        - Global Average Pooling
        - Classifier: FC(128→64) → ReLU → FC(64→num_classes)

    ~135K parameters, ~0.5 MB in float32.
    """

    def __init__(self, num_classes: int = 5, dropout_1: float = 0.3, dropout_2: float = 0.2):
        super(ECGResNet, self).__init__()

        # Convolutional stem
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.block1 = ResidualBlock(32, 32, kernel_size=5)    # (B, 32, 93)
        self.block2 = ResidualBlock(32, 64, kernel_size=5)    # (B, 64, 46)
        self.block3 = ResidualBlock(64, 128, kernel_size=3)   # (B, 128, 23)

        # Global average pooling → length-agnostic
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # (B, 128, 1)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Tensor of shape (batch, 1, 187)

        Returns:
            Tensor of shape (batch, num_classes) — raw logits
        """
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    model = ECGResNet(num_classes=5)
    print(f"ECGResNet — Trainable parameters: {model.count_parameters():,}")

    # Test forward pass
    dummy_input = torch.randn(4, 1, 187)
    output = model(dummy_input)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (4, 5), f"Expected (4, 5), got {output.shape}"
    print("✓ Forward pass OK")
