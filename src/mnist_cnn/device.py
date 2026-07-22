import torch
from torch import nn


class Device:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using: ", self.device)
        # GPU torch package is too large

    def use(self, model: nn.Module) -> nn.Module:
        return model.to(self.device)

    def moving(self, images, targets):
        return images.to(self.device), targets.to(self.device)

    def get_device(self):
        return self.device
