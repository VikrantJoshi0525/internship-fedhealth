"""
Focal Loss for handling severe class imbalance in ECG arrhythmia detection.

In MIT-BIH: N=82.8%, S=2.5%, V=6.6%, F=0.7%, Q=7.4%
Standard CE underperforms on rare classes (S, F). Focal loss down-weights
well-classified (easy) examples and focuses on hard misclassifications.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: focusing parameter. gamma=0 is standard CE.
               gamma=2 is the recommended default.
        alpha: per-class weights (Tensor of shape [num_classes]).
               If None, all classes weighted equally.
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean"
    ):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: raw model output, shape (N, C)
            targets: ground truth class indices, shape (N,)

        Returns:
            Scalar loss (if reduction='mean' or 'sum') or (N,) tensor
        """
        num_classes = logits.size(1)

        # Compute softmax probabilities
        probs = F.softmax(logits, dim=1)  # (N, C)

        # One-hot encode targets
        targets_one_hot = F.one_hot(targets, num_classes).float()  # (N, C)

        # Get probability of correct class: p_t
        p_t = (probs * targets_one_hot).sum(dim=1)  # (N,)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** self.gamma  # (N,)

        # Cross-entropy for correct class: -log(p_t)
        ce_loss = -torch.log(p_t + 1e-8)  # (N,)

        # Apply class weights if provided
        if self.alpha is not None:
            alpha_t = self.alpha[targets]  # (N,)
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


if __name__ == "__main__":
    # Quick test
    torch.manual_seed(42)
    logits = torch.randn(8, 5)
    targets = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2])

    # Without class weights
    fl = FocalLoss(gamma=2.0)
    loss = fl(logits, targets)
    print(f"Focal Loss (no weights): {loss.item():.4f}")

    # With class weights
    weights = torch.tensor([1.0, 33.0, 12.5, 118.0, 11.0])
    fl_weighted = FocalLoss(gamma=2.0, alpha=weights)
    loss_w = fl_weighted(logits, targets)
    print(f"Focal Loss (weighted):   {loss_w.item():.4f}")

    # Compare with standard CE
    ce = nn.CrossEntropyLoss()
    loss_ce = ce(logits, targets)
    print(f"Standard CE Loss:        {loss_ce.item():.4f}")
    print("✓ Focal Loss OK")
