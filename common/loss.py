import torch.nn.functional as F


def focal_loss(inputs, targets, alpha=-1, gamma=4, reduction="mean"):
    """
    Original code: https://github.com/apple/ml-destseg/blob/main/model/losses.py#L13
    """
    inputs = inputs.float()
    targets = targets.float()
    ce_loss = F.binary_cross_entropy(inputs, targets, reduction="none")
    p_t = inputs * targets + (1 - inputs) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()

    return loss


def soft_dice_loss(inputs, targets, eps=1e-6):
    """Batch-wise Soft Dice loss on probability maps [0, 1] for imbalanced defect masks."""
    inputs = inputs.float().reshape(-1)
    targets = targets.float().reshape(-1)
    intersection = (inputs * targets).sum()
    union = inputs.sum() + targets.sum()
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice
