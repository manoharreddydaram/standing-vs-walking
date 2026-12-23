"""Label every person in a video file or webcam stream as standing or walking.

python src/infer_video.py --source clip.mp4 --out out.mp4
python src/infer_video.py --source 0 --show          (webcam)
"""
import argparse
import csv
import json
import os
import subprocess
import time

import cv2
import numpy as np
import torch

from common import crop_person, load_checkpoint, predict_walking
from temporal import Temporal

COLOR = {"standing": (60, 160, 255), "walking": (90, 200, 60)}  # BGR
L_ANKLE, R_ANKLE = 15, 16
HEADER = ["frame", "id", "x1", "y1", "x2", "y2", "p_walking", "ankle_dx", "ankle_dy", "q", "label", "time"]


def draw(frame, box, label, conf):
    x1, y1, x2, y2 = map(int, box)
    c, s = COLOR[label], max(0.5, frame.shape[0] / 1300)
    t = max(2, round(2 * s))
    text = f"{label} {conf:.0%}"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, t)
    top = max(y1, h + 10)
    cv2.rectangle(frame, (x1, y1), (x2, y2), c, t)
    cv2.rectangle(frame, (x1, top - h - 10), (x1 + w + 8, top), c, -1)
    cv2.putText(frame, text, (x1 + 4, top - 6), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), t, cv2.LINE_AA)


def ankle_gap(xy, conf, height):
    if min(conf[L_ANKLE], conf[R_ANKLE]) < 0.5: return np.nan, np.nan
    dx, dy = np.abs(xy[L_ANKLE] - xy[R_ANKLE]) / height  # abs: safe if left and right get swapped
    return float(dx), float(dy)


def run(source, models, pose, device, params=None, out=None, log=None, show=False, min_height=120):
    live = str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 121 else 30.0
    temporal, writer, rows, n, start = Temporal(params) if params else None, None, [], 0, time.time()
    for t in getattr(pose.predictor, "trackers", []): t.reset()  # fresh ids for every video
    while True:
        ok, frame = cap.read()
        if not ok: break
        now = time.time() - start if live else n / fps
        res = pose.track(frame, persist=True, conf=0.35, imgsz=960, verbose=False, device=device)[0]
        people = []
        if res.boxes is not None and res.boxes.id is not None:
            for box, pid, xy, kc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().tolist(),
                                        res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()):
                h = box[3] - box[1]
                if h >= min_height and (kc > 0.5).sum() >= 5:  # real, large enough person
                    people.append((pid, box, *ankle_gap(xy, kc, h)))
        if people:
            probs = predict_walking(models, [crop_person(frame, b) for _, b, _, _ in people], device)
            for (pid, box, dx, dy), p in zip(people, probs):
                q, label = temporal.update(pid, now, float(p), dx, dy) if temporal else (np.nan, "")
                rows.append([n, pid, *[round(float(v), 1) for v in box], round(float(p), 4),
                             round(dx, 4), round(dy, 4), round(q, 4), label, round(now, 4)])
                if temporal: draw(frame, box, label, q if label == "walking" else 1 - q)
        if out:
            if writer is None:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                writer = cv2.VideoWriter(out + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            writer.write(frame)
        n += 1
        if show:
            cv2.imshow("activity (q to quit)", frame)
            if cv2.waitKey(1) & 255 == ord("q"): break
    speed = n / (time.time() - start)
    cap.release()
    if writer:
        writer.release()  # re-encode so it plays in browsers and phones
        done = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out + ".tmp.mp4", "-c:v", "libx264", "-preset", "veryfast",
                               "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]).returncode == 0
        os.remove(out + ".tmp.mp4") if done else os.replace(out + ".tmp.mp4", out)
    if log:
        os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
        with open(log, "w", newline="") as f:
            w = csv.writer(f); w.writerow(HEADER); w.writerows(rows)
    print(f"{os.path.basename(str(source))}: {n} frames, {speed:.1f} FPS", flush=True)
    return rows


if __name__ == "__main__":
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video path, or a webcam number such as 0")
    ap.add_argument("--weights", default="results/model.pt"); ap.add_argument("--temporal", default="results/temporal.json")
    ap.add_argument("--pose", default="yolo26s-pose.pt")
    ap.add_argument("--out"); ap.add_argument("--log"); ap.add_argument("--show", action="store_true")
    ap.add_argument("--min-height", type=int, default=120, help="ignore people smaller than this many pixels")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with open(a.temporal) as f: params = json.load(f)
    run(a.source, load_checkpoint(a.weights, dev), YOLO(a.pose), dev, params, a.out, a.log, a.show, a.min_height)
