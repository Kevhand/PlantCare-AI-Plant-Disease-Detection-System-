import torch
import torch.nn as nn
from torchvision import models


def plant_disease_model():
    model = models.resnet18(pretrained=False)

    model.fc = nn.Linear(
        model.fc.in_features,
        15
    )
    return model