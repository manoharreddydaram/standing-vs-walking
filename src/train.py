"""Compare pretrained backbones and an ensemble with 5-fold CV, then train the winner on all images.

Folds are grouped by blocks of neighbouring JAAD clips, because neighbouring clips can
show the same street and the same people. No group is ever in both train and validation.
"""
import argparse
import csv
import json
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from common import CLASSES, MODELS, SIZE, build_model, letterbox, save_checkpoint, to_tensor, walking_prob

AUG = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomAffine(degrees=7, translate=(0.06, 0.06), scale=(0.85, 1.12), fill=114),
    v2.ColorJitter(0.35, 0.35, 0.25, 0.04),
    v2.RandomGrayscale(0.1),
    v2.RandomApply([v2.GaussianBlur(5, (0.3, 1.8))], 0.3),
])


class Crops(Dataset):
    def __init__(self, images, labels, train):
        self.images, self.labels, self.train = images, labels, train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i]
        if self.train:
            img = AUG(torch.from_numpy(img).permute(2, 0, 1)).permute(1, 2, 0).numpy()
        return to_tensor(img), int(self.labels[i])


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    p = torch.cat([walking_prob(model, x.to(device)).cpu() for x, _ in loader])
    y = torch.cat([y for _, y in loader])
    loss = torch.nn.functional.binary_cross_entropy(p, y.float()).item()
    return p.numpy(), loss, ((p >= 0.5) == y.bool()).float().mean().item()


def fit(key, images, labels, device, epochs, val=None, pretrained=True, seed=42):
    seed_all(seed)
    spec = MODELS[key]
    model = build_model(key, pretrained).to(device)
    head = list(model.get_classifier().parameters())
    ids = {id(p) for p in head}
    groups = [{"params": head, "lr": spec["head_lr"]}]
    if spec["tune"] != "head":
        groups.append({"params": [p for p in model.parameters() if p.requires_grad and id(p) not in ids], "lr": spec["lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    loader = DataLoader(Crops(images, labels, True), batch_size=16, shuffle=True, num_workers=2, drop_last=True)
    total, warm = epochs * len(loader), max(1, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    hist = []
    for _ in range(epochs):
        model.train(spec["tune"] == "all")
        run, hit, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, dtype=torch.float16 if amp else torch.bfloat16, enabled=amp):
                out = model(x)
                loss = lossf(out, y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item() * len(y); hit += (out.argmax(1) == y).sum().item(); n += len(y)
        row = {"train_loss": run / n, "train_acc": hit / n}
        if val:
            _, row["val_loss"], row["val_acc"] = evaluate(model, val, device)
        hist.append(row)
    return model, hist


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision=pr, recall=rc, f1=f1, roc_auc=roc_auc_score(y, p))


def plot_curves(hists, key, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, m in zip(ax, ("loss", "acc")):
        for part, c in (("train", "#2a6fbb"), ("val", "#d9622b")):
            v = np.array([[e[f"{part}_{m}"] for e in h] for h in hists])
            x = np.arange(1, v.shape[1] + 1)
            a.plot(x, v.mean(0), color=c, label="validation" if part == "val" else part)
            a.fill_between(x, v.min(0), v.max(0), color=c, alpha=0.15)
        a.set_xlabel("epoch"); a.set_ylabel({"loss": "loss", "acc": "accuracy"}[m]); a.legend(); a.grid(alpha=0.3)
    fig.suptitle(f"{key}: mean over folds (shaded = fold min to max)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(y, p, key, path):
    cm = confusion_matrix(y, p >= 0.5)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASSES); ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{key}: out-of-fold predictions")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_mistakes(images, y, p, path):
    wrong = [i for i in np.argsort(-np.abs(p - y)) if (p[i] >= 0.5) != y[i]][:12]
    if not wrong: return
    fig, ax = plt.subplots(2, 6, figsize=(13, 5))
    for a in ax.flat: a.axis("off")
    for a, i in zip(ax.flat, wrong):
        a.imshow(images[i]); a.set_title(f"true {CLASSES[y[i]]}\np(walking) = {p[i]:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true", help="quick code check with random weights")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    if device == "cpu" and not a.smoke:
        print("WARNING: no GPU found, this will be slow")

    with open(f"{a.data}/labels.csv") as f:
        rows = list(csv.DictReader(f))
    images = [letterbox(cv2.imread(f"{a.data}/images/{r['file']}")) for r in rows]
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    groups = np.array([r["group"] for r in rows])
    print(f"{len(y)} images: {(y == 0).sum()} standing, {(y == 1).sum()} walking, {len(set(groups))} groups")

    splits = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=42).split(images, y, groups))
    report, oof = {}, {}
    for key, spec in MODELS.items():
        epochs = 1 if a.smoke else spec["epochs"]
        p, hists, accs = np.zeros(len(y)), [], []
        for k, (tr, va) in enumerate(splits):
            val = DataLoader(Crops([images[i] for i in va], y[va], False), batch_size=32)
            model, h = fit(key, [images[i] for i in tr], y[tr], device, epochs, val, not a.smoke)
            p[va], _, acc = evaluate(model, val, device)  # last epoch, not the best one
            hists.append(h); accs.append(acc)
            print(f"{key} fold {k + 1}: {len(va)} val images, accuracy {acc:.3f}", flush=True)
        report[key] = {**metrics(y, p), "fold_accuracy": accs, "fold_std": float(np.std(accs))}
        oof[key] = p
        plot_curves(hists, key, f"{a.out}/curves_{key}.png")
        plot_confusion(y, p, key, f"{a.out}/confusion_{key}.png")
        print(key, {m: round(v, 3) for m, v in report[key].items() if m != "fold_accuracy"}, flush=True)

    # Ensemble: the CNN plus the better of the two transformer variants
    rank = lambda k: (report[k]["f1"], report[k]["roc_auc"])
    members = ["convnext", max(("dinov2_head", "dinov2_ft"), key=rank)]
    oof["ensemble"] = np.mean([oof[m] for m in members], axis=0)
    accs = [float(((oof["ensemble"][va] >= 0.5) == y[va]).mean()) for _, va in splits]
    report["ensemble"] = {**metrics(y, oof["ensemble"]), "fold_accuracy": accs, "fold_std": float(np.std(accs)), "members": members}
    plot_confusion(y, oof["ensemble"], "ensemble", f"{a.out}/confusion_ensemble.png")
    print("ensemble", members, {m: round(v, 3) for m, v in report["ensemble"].items() if isinstance(v, float)}, flush=True)

    best = max(report, key=rank)
    final = members if best == "ensemble" else [best]
    print("winner:", best, final)
    plot_mistakes(images, y, oof[best], f"{a.out}/mistakes.png")
    with open(f"{a.out}/predictions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "label"] + [f"p_walking_{k}" for k in oof])
        for i, r in enumerate(rows): w.writerow([r["file"], r["label"]] + [f"{oof[k][i]:.4f}" for k in oof])
    models = {k: fit(k, images, y, device, 1 if a.smoke else MODELS[k]["epochs"], None, not a.smoke)[0] for k in final}
    save_checkpoint(models, f"{a.out}/model.pt")
    with open(f"{a.out}/metrics.json", "w") as f:
        json.dump({"winner": best, "members": final, "models": report}, f, indent=2)
    print("saved", f"{a.out}/model.pt")


if __name__ == "__main__":
    main()
