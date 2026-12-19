"""QalamAI training: teaches a model to recognise one letter from its picture.
Trained from scratch (random start, no pre-trained model).

    python train.py --model cnn --aug --name cnn_aug        (main model)
    python train.py --model mlp --name mlp_baseline         (simple baseline to compare with)
    python train.py --model cnn --name cnn_noaug            (same CNN without augmentation)
Models: mlp (simple, no "eyes" for shapes), cnn_small, cnn
Saves: models/<name>.pt (the trained model) and results/<name>_log.csv (progress per epoch)
"""
import argparse, csv, json, os, random, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2 as T


class LetterSet(torch.utils.data.Dataset):
    """All pictures are loaded into memory ONCE (fast on Windows, where opening
    thousands of small files every round is slow)."""
    def __init__(self, rows, class_index, size, augment=False, label=""):
        self.rows, self.ci, self.size = rows, class_index, size
        self.aug = T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.85, 1.1), shear=8) if augment else None
        self.images = np.zeros((len(rows), size, size), np.uint8)
        t0 = time.time()
        for i, r in enumerate(rows):
            img = Image.open(r["path"]).convert("L")
            if img.size != (size, size):
                img = img.resize((size, size), Image.BILINEAR)
            self.images[i] = np.asarray(img)
            if label and (i + 1) % 1000 == 0:
                print(f"  loading {label} pictures: {i + 1}/{len(rows)}", flush=True)
        if label:
            print(f"  loaded {len(rows)} {label} pictures in {time.time() - t0:.0f}s", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i].astype(np.float32) / 255.0)[None]
        if self.aug is not None:
            x = self.aug(x)
            if random.random() < 0.3:                      # thicker pen
                x = F.max_pool2d(x[None], 3, 1, 1)[0]
            elif random.random() < 0.3:                    # thinner pen
                x = -F.max_pool2d(-x[None], 3, 1, 1)[0]
        return x, self.ci[self.rows[i]["class"]]


def build_model(kind, n_classes, size):
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                             nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                             nn.MaxPool2d(2))
    if kind == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(size * size, 512), nn.ReLU(), nn.Dropout(0.3),
                             nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, n_classes))
    if kind == "cnn_small":
        return nn.Sequential(block(1, 16), block(16, 32), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                             nn.Dropout(0.3), nn.Linear(32 * 16, n_classes))
    if kind == "cnn":
        return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(4),
                             nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * 16, 256), nn.ReLU(),
                             nn.Dropout(0.4), nn.Linear(256, n_classes))
    raise ValueError(kind)


def accuracy(model, loader, device):
    model.eval(); ok = n = 0
    with torch.no_grad():
        for x, y in loader:
            ok += (model(x.to(device)).argmax(1).cpu() == y).sum().item(); n += len(y)
    return ok / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split")
    ap.add_argument("--model", choices=["mlp", "cnn_small", "cnn"], default="cnn")
    ap.add_argument("--aug", action="store_true", help="random small rotations/shifts/pen thickness")
    ap.add_argument("--no-fonts", action="store_true", help="train on handwriting only")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    name = a.name or f"{a.model}{'_aug' if a.aug else ''}"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = Path(a.split)
    classes = json.load(open(split / "classes.json", encoding="utf-8"))
    ci = {c["name"]: i for i, c in enumerate(classes)}
    rows = list(csv.DictReader(open(split / "split.csv", encoding="utf-8")))
    if a.no_fonts:
        rows = [r for r in rows if not r["writer"].startswith("font_")]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    dl = lambda rs, aug, sh, lab: torch.utils.data.DataLoader(LetterSet(rs, ci, a.size, aug, lab), batch_size=a.batch,
                                                              shuffle=sh, num_workers=0)
    train_dl, val_dl = dl(tr, a.aug, True, "train"), dl(va, False, False, "val")

    model = build_model(a.model, len(classes), a.size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {a.model}, {n_params:,} parameters, {len(tr)} train / {len(va)} val pictures, "
          f"{len(classes)} classes, device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    Path("models").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)
    log = open(f"results/{name}_log.csv", "w", newline="")
    lw = csv.writer(log); lw.writerow(["epoch", "train_loss", "train_acc", "val_acc", "seconds"])
    best, t0 = -1, time.time()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    for ep in range(1, a.epochs + 1):
        model.train(); tot = ok = n = 0
        for b, (x, y) in enumerate(train_dl, 1):
            if ep == 1 and b == 20:
                per = (time.time() - t0) / 20
                print(f"  (about {per * len(train_dl):.0f}s per epoch, {per * len(train_dl) * a.epochs / 60:.0f} min in total)", flush=True)
            x, y = x.to(device), y.to(device)
            out = model(x); loss = loss_fn(out, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); ok += (out.argmax(1) == y).sum().item(); n += len(y)
        va_acc = accuracy(model, val_dl, device)
        lw.writerow([ep, round(tot / n, 4), round(ok / n, 4), round(va_acc, 4), round(time.time() - t0)])
        log.flush()
        mark = ""
        if va_acc > best:
            best = va_acc
            torch.save({"state": model.state_dict(), "model": a.model, "size": a.size, "classes": classes,
                        "aug": a.aug, "fonts": not a.no_fonts, "n_train": len(tr), "epoch": ep},
                       f"models/{name}.pt")
            mark = "  <- best so far, saved"
        print(f"epoch {ep:2d}/{a.epochs}  loss {tot / n:.3f}  train acc {ok / n:.1%}  val acc {va_acc:.1%}{mark}")
    print(f"Done in {time.time() - t0:.0f}s. Best val acc {best:.1%}. Model: models/{name}.pt")
    print(f"Next: python evaluate.py --model models/{name}.pt")


if __name__ == "__main__":
    main()
