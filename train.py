"""
Training model klasifikasi cuaca.

Cara pakai:
    python train.py                       # dataset di folder ./dataset
    python train.py --data "path/ke/dataset" --epochs 15

Hasilnya disimpan ke model.pth (dipakai oleh app.py).
"""
import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

IMG_SIZE = 224
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # statistik ImageNet


def find_root(path):
    """Masuk ke dalam folder sampai ketemu folder yang isinya langsung folder-folder kelas.
    (Dataset Kaggle sering terbungkus folder dobel.)"""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Folder dataset tidak ditemukan: {p.resolve()}")
    while True:
        subs = [d for d in p.iterdir() if d.is_dir()]
        has_img = any(f.suffix.lower() in IMG_EXT for f in p.iterdir() if f.is_file())
        if len(subs) == 1 and not has_img:
            p = subs[0]
        else:
            return p


def run_epoch(model, loader, device, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder dataset")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="model.pth")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_root(args.data)
    print(f"Dataset : {root}")
    print(f"Device  : {device}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.1, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Dua ImageFolder dengan transform berbeda, indeks split-nya sama:
    # augmentasi hanya untuk train, val/test tetap bersih.
    base = datasets.ImageFolder(root)
    classes = base.classes
    n = len(base)
    idx = list(range(n))
    random.Random(42).shuffle(idx)
    n_test, n_val = int(0.15 * n), int(0.15 * n)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    train_full = datasets.ImageFolder(root, transform=train_tf)
    eval_full = datasets.ImageFolder(root, transform=eval_tf)
    train_dl = DataLoader(Subset(train_full, train_idx), args.batch, shuffle=True)
    val_dl = DataLoader(Subset(eval_full, val_idx), args.batch)
    test_dl = DataLoader(Subset(eval_full, test_idx), args.batch)

    print(f"Kelas   : {classes}")
    print(f"Gambar  : {n} (train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)})\n")

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, device, loss_fn, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, device, loss_fn)
        mark = ""
        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "img_size": IMG_SIZE}, args.out)
            mark = "  <- model terbaik, disimpan"
        print(f"Epoch {epoch:2d}/{args.epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} | {time.time() - t0:.0f}s{mark}")

    # Evaluasi akhir di data test dengan model terbaik
    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc = run_epoch(model, test_dl, device, loss_fn)
    print(f"\nAkurasi test: {te_acc:.3f}")
    print(f"Model disimpan di: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
