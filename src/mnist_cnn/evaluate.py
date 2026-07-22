import torch
from torch import nn
from torch.utils.data import DataLoader
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_predictions: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in test_loader:
            logits = model(images)
            loss = criterion(logits, targets)

            total_loss += loss.item() * targets.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == targets).sum().item()
            total_samples += targets.size(0)
            all_predictions.extend(predictions.tolist())
            all_targets.extend(targets.tolist())

    average_test_loss = total_loss / total_samples
    test_accuracy = total_correct / total_samples
    c_matrix:NDArray = confusion_matrix(all_targets, all_predictions)
    return average_test_loss, test_accuracy, c_matrix
