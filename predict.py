"""
Simple CLI inference script.

Example:
    python predict.py --ckpt checkpoints/cnn_best.pt --image data/images/example.png
"""

import argparse

import torch
from PIL import Image
from torchvision import transforms

from models import build_model


def load_model(ckpt_path: str, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt.get("config", {})
    model_name = cfg_dict.get("model_name", "cnn")

    model = build_model(model_name)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, cfg_dict


def main():
    parser = argparse.ArgumentParser(description="Run inference on a single image.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (*.pt) from train.py.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg_dict = load_model(args.ckpt, device=device)

    img_size = cfg_dict.get("img_size", 75)

    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    img = Image.open(args.image).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits).item()

    label = "iceberg" if prob >= 0.5 else "ship"
    print(f"Prediction: {label} (prob={prob:.4f})")


if __name__ == "__main__":
    main()
