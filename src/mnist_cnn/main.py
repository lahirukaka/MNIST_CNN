from mnist_cnn.data import load_mnist_datasets, create_data_loaders
from mnist_cnn.DigitCNN import DigitCNN
from mnist_cnn.train import create_training_components, train_one_epoch
from mnist_cnn.evaluate import evaluate_model
from mnist_cnn.device import Device
from mnist_cnn.artifacts import save_artifacts


def main() -> None:
    device = Device()
    train_dataset, test_dataset, target_names = load_mnist_datasets()
    train_loader, test_loader = create_data_loaders(
        train_dataset, test_dataset, batch_size=64
    )

    model = device.use(DigitCNN())
    criterion, optimizer = create_training_components(model)

    epochs = 5

    for epoch in range(epochs):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        test_loss, test_accuracy, matrix = evaluate_model(model, test_loader, criterion)

        print(
            f"Epoch {epoch + 1} "
            f"Train Loss={train_loss:.4f} "
            f"Train Acc={train_accuracy * 100:.2f}% "
            f"Test Loss: {test_loss:.4f} "
            f"Test Accuracy: {test_accuracy * 100:.2f}%"
        )
        print("Confusion Matrix:")
        print(matrix)

    save_artifacts(model, target_names)


if __name__ == "__main__":
    main()
