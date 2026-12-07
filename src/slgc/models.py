"""Planner networks."""

import torch.nn as nn


def resnet18_gn(num_classes=2, group_size=16):
    """ResNet-18, randomly initialised, with GroupNorm (16 channels per group) in place of BatchNorm.

    The same change Diffusion Policy makes to its ResNet-18 image encoder. With GroupNorm an image's output does not
    depend on the rest of the batch, so training and evaluation behave the same, and small datasets and batches are
    fine. Global average pooling and a linear layer give the class logits.
    """
    import torchvision

    return torchvision.models.resnet18(weights=None, num_classes=num_classes,
                                       norm_layer=lambda c: nn.GroupNorm(c // group_size, c))
