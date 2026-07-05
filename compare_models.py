# compare_models.py
import torch
from config import TrainConfig
from dataset import create_dataloaders
from models import build_model
from train import evaluate

def eval_ckpt(ckpt_path, model_name):
    cfg = TrainConfig()
    cfg.model_name = model_name

    device = cfg.device
    _, _, test_loader = create_dataloaders(
        csv_path=cfg.data_csv,
        img_root=cfg.img_root,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        val_fraction=cfg.val_fraction,
        test_fraction=cfg.test_fraction,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    model = build_model(model_name).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    import torch.nn as nn
    criterion = nn.BCEWithLogitsLoss()
    metrics = evaluate(model, test_loader, criterion, device)
    return metrics

def main():
    configs = [
        ("cnn", "checkpoints/cnn_best.pt"),
        ("vgg16", "checkpoints/vgg16_best.pt"),
        ("resnet50", "checkpoints/resnet50_best.pt"),
    ]

    for name, path in configs:
        try:
            m = eval_ckpt(path, name)
            print(f"{name.upper()} @ {path}")
            print(m)
            print("-" * 60)
        except FileNotFoundError:
            print(f"Skipping {name}, checkpoint not found: {path}")

if __name__ == "__main__":
    main()
