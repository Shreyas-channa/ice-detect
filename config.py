import torch
from dataclasses import dataclass

@dataclass
class TrainConfig:
    data_csv: str = "data/labels.csv"        # CSV with columns: image_path,label
    img_root: str = "data/images"            # Root folder for image paths in CSV
    img_size: int = 75
    batch_size: int = 32
    num_epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    model_name: str = "cnn"                  # "cnn", "vgg16", or "resnet50"
    out_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
