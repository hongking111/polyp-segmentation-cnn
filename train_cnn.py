from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from config import (
    BATCH_SIZE,
    DATASET_ROOT,
    DEVICE,
    EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODEL_PATH,
    NUM_WORKERS,
    RANDOM_SEED,
    THRESHOLD,
    WEIGHT_DECAY,
)


class SegmentationDataset(Dataset):
    def __init__(self, root: Path, split: str, size: int = 256):
        self.image_dir = root / "images" / split
        self.mask_dir = root / "masks" / split
        self.names = sorted(p.name for p in self.image_dir.glob("*.png"))
        self.size = size
        if not self.names:
            raise FileNotFoundError(f"No PNG files found in {self.image_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = Image.open(self.image_dir / name).convert("RGB")
        mask = Image.open(self.mask_dir / name).convert("L")
        image = image.resize((self.size, self.size), Image.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.NEAREST)
        image = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mask = torch.from_numpy((np.asarray(mask, dtype=np.uint8) > 127).astype(np.float32))[None]
        return image, mask


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = DoubleConv(3, 32), DoubleConv(32, 64), DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(128, 256)
        self.up3, self.d3 = nn.ConvTranspose2d(256, 128, 2, 2), DoubleConv(256, 128)
        self.up2, self.d2 = nn.ConvTranspose2d(128, 64, 2, 2), DoubleConv(128, 64)
        self.up1, self.d1 = nn.ConvTranspose2d(64, 32, 2, 2), DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.e1(x); x2 = self.e2(self.pool(x1)); x3 = self.e3(self.pool(x2))
        b = self.bottleneck(self.pool(x3))
        y = self.d3(torch.cat([self.up3(b), x3], 1))
        y = self.d2(torch.cat([self.up2(y), x2], 1))
        y = self.d1(torch.cat([self.up1(y), x1], 1))
        return self.out(y)


def dice_loss(logits, target):
    prob = torch.sigmoid(logits)
    smooth = 1.0
    inter = (prob * target).sum(dim=(1, 2, 3))
    return (1 - (2 * inter + smooth) / (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + smooth)).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); scores = []
    for image, mask in loader:
        pred = (torch.sigmoid(model(image.to(device))) > THRESHOLD).float()
        target = mask.to(device)
        inter = (pred * target).sum(dim=(1, 2, 3))
        scores.extend(((2 * inter + 1) / (pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)).cpu().tolist())
    return float(np.mean(scores))


def main():
    random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)
    device = torch.device(DEVICE or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Training device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    train = DataLoader(SegmentationDataset(DATASET_ROOT, "train", IMAGE_SIZE), BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val = DataLoader(SegmentationDataset(DATASET_ROOT, "val", IMAGE_SIZE), BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test = DataLoader(SegmentationDataset(DATASET_ROOT, "test", IMAGE_SIZE), BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    model = SmallUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    bce = nn.BCEWithLogitsLoss()
    best = -1
    for epoch in range(1, EPOCHS + 1):
        model.train(); losses = []
        for image, mask in train:
            image, mask = image.to(device), mask.to(device)
            optimizer.zero_grad(); logits = model(image)
            loss = bce(logits, mask) + dice_loss(logits, mask)
            loss.backward(); optimizer.step(); losses.append(loss.item())
        val_dice = evaluate(model, val, device)
        print(f"Epoch {epoch:03d}/{EPOCHS} loss={np.mean(losses):.4f} val_dice={val_dice:.4f}")
        if val_dice > best:
            best = val_dice
            torch.save({"model": model.state_dict(), "val_dice": best}, MODEL_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model"])
    print(f"Best validation Dice: {checkpoint['val_dice']:.4f}")
    print(f"Test Dice: {evaluate(model, test, device):.4f}")


if __name__ == "__main__":
    main()
