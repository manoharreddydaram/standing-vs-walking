"""Turn per-frame evidence into a steady label for each tracked person.

A walking person looks "standing" every time their legs pass each other, so averaging frames
washes the walk out. Over a short window we use two cues instead:
  stride: 80th percentile of the classifier's p(walking), i.e. "was there a clear stride recently?"
  swing:  how much the gap between the ankles opens and closes (from pose keypoints)
A small logistic regression combines them. It is fitted on tuning clips, never on test clips.
"""
from collections import defaultdict, deque

import numpy as np

QUANTILE, MIN_POINTS = 0.8, 6


def spread(v):
    return float(np.quantile(v, 0.9) - np.quantile(v, 0.1))


def cues(history):
    """history: list of (time, p_walking, ankle_dx, ankle_dy). Ankle gaps are in body heights, NaN if hidden."""
    a = np.array(history, float)
    ok = ~np.isnan(a[:, 2])
    swing = spread(a[ok, 2]) + spread(a[ok, 3]) if ok.sum() >= MIN_POINTS else np.nan
    return float(np.quantile(a[:, 1], QUANTILE)), swing


def sigmoid(z):
    return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))


class Temporal:
    def __init__(self, params, low=0.4, high=0.6):
        self.w, self.low, self.high = params, low, high
        self.history, self.label = defaultdict(deque), {}

    def update(self, pid, t, p, dx, dy):
        h = self.history[pid]
        h.append((t, p, dx, dy))
        while h[0][0] < t - self.w["window"]: h.popleft()
        stride, swing = cues(h)
        if np.isnan(swing):
            c = self.w["stride_only"]; q = sigmoid(c[0] + c[1] * stride)
        else:
            c = self.w["both"]; q = sigmoid(c[0] + c[1] * stride + c[2] * swing)
        old = self.label.get(pid)
        if q >= self.high: old = "walking"
        elif q <= self.low: old = "standing"
        elif old is None: old = "walking" if q >= 0.5 else "standing"
        self.label[pid] = old
        return q, old
