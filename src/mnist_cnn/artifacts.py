import json
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


def save_artifacts(
    model: nn.Module,
    target_names: Sequence[str] | np.ndarray,
    output_directory: str = "artifacts",
) -> tuple[Path, Path, Path]:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = output_path / "mnist_cnn_model.pt"
    metadata_path = output_path / "mnist_cnn_metadata.json"

    if isinstance(target_names, np.ndarray):
        ordered_target_names = [str(name) for name in target_names.tolist()]
    else:
        ordered_target_names = [str(name) for name in target_names]

    metadata = {
        "model_name": "MnistCNN",
        "model_version": "1.0",
        "input": {"height": 28, "width": 28, "channels": 1},
        "class_count": 10,
        "target_names": ordered_target_names,
        "preprocessing": {
            "resize": [28, 28],
            "grayscale": "true",
        },
    }

    torch.save(model.state_dict(), model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return model_path, metadata_path
