"""Fit the temporal step on tuning clips, then score the whole pipeline once on held-out test clips.

Training images, tuning clips and test clips never share a clip or a neighbouring clip.
Tracked boxes are matched to JAAD's hand-labelled boxes (IoU >= 0.5) and compared frame by frame.
"""
import argparse
import csv
import json
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from common import load_checkpoint
from infer_video import run
from temporal import Temporal, cues


def truth(path):
    out = defaultdict(list)
    for t in ET.parse(path).getroot().findall("track"):
        if t.get("label") != "pedestrian": continue
        for b in t.findall("box"):
            a = {x.get("name"): x.text for x in b.findall("attribute")}
            if a["occlusion"] == "none":
                out[int(b.get("frame"))].append((a["id"], a["action"], [float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]))
    return out


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def tracks(rows, gt, clip):
    """Group rows by track id and attach the true (person, action) where a labelled box matches."""
    by_frame, label, out = defaultdict(list), {}, defaultdict(list)
    for i, r in enumerate(rows): by_frame[r[0]].append(i)
    for f, idx in by_frame.items():
        pairs = sorted(((iou(rows[i][2:6], g[2]), i, j) for i in idx for j, g in enumerate(gt.get(f, []))), reverse=True)
        used = set()
        for v, i, j in pairs:
            if v < 0.5: break
            if i in label or j in used: continue
            used.add(j); label[i] = (gt[f][j][0], gt[f][j][1])
    for i, r in enumerate(rows): out[r[1]].append((r[11], r[6], r[7], r[8], label.get(i)))
    return [(clip, t) for t in out.values()]


def features(trs, window):
    X, y, who, clip = [], [], [], []
    for c, t in trs:
        start = 0
        for i, (now, *_, lab) in enumerate(t):
            while t[start][0] < now - window: start += 1
            if lab:
                X.append(cues([r[:4] for r in t[start:i + 1]])); y.append(lab[1] == "walking"); who.append(lab); clip.append(c)
    return np.array(X), np.array(y), who, np.array(clip)


def weights(y, who):
    """Every person counts the same, and both classes count the same."""
    n = defaultdict(int)
    for k in who: n[k] += 1
    w = np.array([1 / n[k] for k in who])
    for c in (True, False):
        if (y == c).any(): w[y == c] /= w[y == c].sum()
    return w * len(y) / 2


def fit(X, y, who):
    lr = lambda A, k: (lambda m: [float(m.intercept_[0]), *map(float, m.coef_[0])])(
        LogisticRegression(C=10).fit(A[k], y[k], sample_weight=weights(y[k], [who[i] for i in np.where(k)[0]])))
    return {"stride_only": lr(X[:, :1], np.ones(len(y), bool)), "both": lr(X, ~np.isnan(X[:, 1]))}


def score(pairs):
    """pairs: (person, true, predicted). Reports frame accuracy and the mean over people."""
    s = {}
    by = defaultdict(list)
    for who, true, pred in pairs: by[(who, true)].append(pred == true)
    for c in ("standing", "walking"):
        v = [np.mean(x) for k, x in by.items() if k[1] == c]
        f = [z for k, x in by.items() if k[1] == c for z in x]
        s[f"{c}_recall"] = float(np.mean(f)) if f else None
        s[f"{c}_people_correct"] = f"{sum(m > 0.5 for m in v)}/{len(v)}"
    s["accuracy"] = float(np.mean([z for x in by.values() for z in x])) if by else None
    if None not in (s["standing_recall"], s["walking_recall"]):
        s["balanced_accuracy"] = (s["standing_recall"] + s["walking_recall"]) / 2
    return s


def replay(trs, how, params=None):
    out = []
    for _, t in trs:
        tm, hist = Temporal(params) if params else None, []
        for now, p, dx, dy, lab in t:
            if how == "single_frame": pred = p >= 0.5
            elif how == "average_1s":
                hist = [h for h in hist if h[0] >= now - 1] + [(now, p)]
                pred = np.mean([h[1] for h in hist]) >= 0.5
            else: pred = tm.update(0, now, p, np.nan if how == "stride_only" else dx, np.nan if how == "stride_only" else dy)[1] == "walking"
            if lab: out.append((lab[0], lab[1], "walking" if pred else "standing"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="folder with JAAD video_XXXX.mp4 files")
    ap.add_argument("--annotations", required=True, help="JAAD annotations folder")
    ap.add_argument("--splits", default="data/video_splits.json")
    ap.add_argument("--weights", default="results/model.pt"); ap.add_argument("--pose", default="yolo26s-pose.pt")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, pose = load_checkpoint(a.weights, dev), YOLO(a.pose)
    with open(a.splits) as f: splits = json.load(f)

    def process(ids, part, params=None):
        trs = []
        for i in ids:
            v = f"video_{i:04d}"
            rows = run(f"{a.clips}/{v}.mp4", models, pose, dev, params,
                       f"{a.out}/videos/{v}.mp4" if params else None, f"{a.out}/logs_{part}/{v}.csv")
            trs += tracks(rows, truth(f"{a.annotations}/{v}.xml"), v)
        return trs

    print("== tuning clips ==")
    tune = process(splits["dev"], "tuning")
    best = None
    for window in (0.75, 1.0, 1.5):  # window length picked by leave-one-clip-out on the tuning clips
        X, y, who, clip = features(tune, window)
        pairs = []
        for c in sorted(set(clip)):
            k = np.where(clip != c)[0]
            if len(set(y[k])) < 2: continue
            params = {"window": window, **fit(X[k], y[k], [who[i] for i in k])}
            pairs += replay([t for t in tune if t[0] == c], "both", params)
        s = score(pairs)["balanced_accuracy"]
        print(f"window {window}s: tuning balanced accuracy {s:.3f}")
        if best is None or s > best[0]: best = (s, window)
    X, y, who, _ = features(tune, best[1])
    params = {"window": best[1], **fit(X, y, who)}
    with open(f"{a.out}/temporal.json", "w") as f: json.dump(params, f, indent=2)
    print("temporal step:", params)

    print("== held-out test clips ==")
    test = process(splits["test"], "test", params)
    report = {"tuning_leave_one_clip_out": best[0], "test_clips": len(splits["test"])}
    for how in ("single_frame", "average_1s", "stride_only", "full"):
        report[how] = score(replay(test, how, params if how in ("stride_only", "full") else None))
        print(how, {k: round(v, 3) if isinstance(v, float) else v for k, v in report[how].items()}, flush=True)
    report["per_clip_full"] = {c: score(replay([t for t in test if t[0] == c], "full", params)) for c in sorted({t[0] for t in test})}
    with open(f"{a.out}/video_metrics.json", "w") as f: json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
