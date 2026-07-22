import torch
from torch import nn


class DigitCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.layer1 = nn.Conv2d(
            in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1
        )
        self.batchnorm1 = nn.BatchNorm2d(16)
        self.max_pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1
        )
        self.max_pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.layer3 = nn.Linear(in_features=32 * 7 * 7, out_features=128)
        self.batchnorm3 = nn.BatchNorm1d(128)
        self.layer4 = nn.Linear(in_features=128, out_features=10)

        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.batchnorm1(x)
        x = self.activation(x)
        x = self.max_pool1(x)

        x = self.layer2(x)
        x = self.activation(x)
        x = self.max_pool2(x)

        x = torch.flatten(x, start_dim=1)

        x = self.layer3(x)
        x = self.batchnorm3(x)
        x = self.activation(x)

        x = self.layer4(x)

        return x
