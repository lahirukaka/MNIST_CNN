import torch
from torch import nn
from torch.utils.data import DataLoader
from mnist_cnn.device import Device


def create_training_components(
    model: nn.Module,
) -> tuple[nn.CrossEntropyLoss, torch.optim.Adam]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    return criterion, optimizer


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: Device,
) -> tuple[float, float]:
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in train_loader:
        images, targets = device.moving(images, targets)
        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        predictions = logits.argmax(dim=1)
        total_correct += (predictions == targets).sum().item()
        total_samples += targets.size(0)

    average_training_loss = total_loss / total_samples
    training_accuracy = total_correct / total_samples

    return average_training_loss, training_accuracy
