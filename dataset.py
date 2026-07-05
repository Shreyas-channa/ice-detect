import os
from typing import Tuple

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
# from sklearn.model_version import train_test_split  # if error, change to from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split


class IcebergDataset(Dataset):
    """
    Dataset for iceberg vs ship classification.

    Expects a CSV with columns:
      - image_path: relative path to the image file
      - label: 0 for ship, 1 for iceberg
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_root: str,
        img_size: int = 75,
        augment: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_root = img_root
        self.img_size = img_size

        base_transforms = [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            # ImageNet normalization so it works for VGG/ResNet too
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]

        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        else:
            self.transform = transforms.Compose(base_transforms)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_root, row["image_path"])
        label = int(row["label"])

        img = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return img_tensor, label_tensor


def create_dataloaders(
    csv_path: str,
    img_root: str,
    img_size: int,
    batch_size: int,
    val_fraction: float,
    test_fraction: float,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Creates train/val/test dataloaders with stratified splits.
    """
    df = pd.read_csv(csv_path)
    assert "image_path" in df.columns and "label" in df.columns, \
        "CSV must contain 'image_path' and 'label' columns."

    # Stratified split into train / temp
    train_df, temp_df = train_test_split(
        df,
        test_size=val_fraction + test_fraction,
        stratify=df["label"],
        random_state=seed,
    )

    # Split temp into val / test
    val_rel = val_fraction / (val_fraction + test_fraction)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - val_rel,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_ds = IcebergDataset(train_df, img_root, img_size, augment=True)
    val_ds = IcebergDataset(val_df, img_root, img_size, augment=False)
    test_ds = IcebergDataset(test_df, img_root, img_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
