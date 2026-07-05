import argparse
import os
from tqdm.auto import tqdm, trange

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter

from config import TrainConfig
from dataset import create_dataloaders
from models import build_model
from utils import compute_metrics, set_seed


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device: str,
):
    model.train()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc="Train", leave=False):
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = avg_loss
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion,
    device: str,
):
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    for imgs, labels in tqdm(loader, desc="Val/Test", leave=False):
        imgs = imgs.to(device)
        labels = labels.to(device)

        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * imgs.size(0)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = avg_loss
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train iceberg vs ship classifier (paper-only scope).")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "vgg16", "resnet50"])
    parser.add_argument("--data_csv", type=str, default=None, help="CSV with image_path,label.")
    parser.add_argument("--img_root", type=str, default=None, help="Root directory for images.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()

    cfg = TrainConfig()
    if args.data_csv:
        cfg.data_csv = args.data_csv
    if args.img_root:
        cfg.img_root = args.img_root
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    cfg.model_name = args.model

    os.makedirs(cfg.out_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    set_seed(cfg.seed)

    train_loader, val_loader, test_loader = create_dataloaders(
        csv_path=cfg.data_csv,
        img_root=cfg.img_root,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        val_fraction=cfg.val_fraction,
        test_fraction=cfg.test_fraction,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    device = cfg.device
    model = build_model(cfg.model_name).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    writer = SummaryWriter(log_dir=os.path.join("logs", cfg.model_name))

    best_val_f1 = 0.0
    best_ckpt_path = os.path.join(cfg.out_dir, f"{cfg.model_name}_best.pt")

    # for epoch in range(1, cfg.num_epochs + 1):
    for epoch in trange(1, cfg.num_epochs + 1, desc="Epochs"):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch}/{cfg.num_epochs} "
            f"| train_loss={train_metrics['loss']:.4f}, train_acc={train_metrics['accuracy']:.4f}, train_f1={train_metrics['f1']:.4f} "
            f"| val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}, val_f1={val_metrics['f1']:.4f}"
        )

        # Log to TensorBoard
        writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
        writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("Acc/train", train_metrics["accuracy"], epoch)
        writer.add_scalar("Acc/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("F1/train", train_metrics["f1"], epoch)
        writer.add_scalar("F1/val", val_metrics["f1"], epoch)

        # Save best based on validation F1
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
            print(f"  -> New best model saved at {best_ckpt_path} (val_f1={best_val_f1:.4f})")

    # Final test evaluation on best checkpoint
    print("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)
    print("TEST METRICS:", test_metrics)

    writer.close()


if __name__ == "__main__":
    main()
