"""Bound a signed linear sum of one or two hard-clipped logistic masks.

Work in small batches of parameter boxes. Enclose values and partial
derivatives on each frequency bin, including both derivatives at a kink.
Use a direct interval minimum and the mean value theorem. A box can be
discarded only with a lower bound or by reducing the minimization to a face.
"""

from __future__ import annotations

import numpy as np

from scripts.mirror_envelopes import F

# Saturate tiny edge odds in the *search coordinates* only. The separate
# verification margin pays for this approximation on the +/-5 Hz window.
LOG_MIN = -25.0
LOG_MAX = 0.85  # greater than log((1 - 0.3) / 0.3)
LOG_FLOOR = np.log((1 - F) / F)


def certify(bounds, lower, upper, threshold=None, max_boxes=400_000):
    """Return a lower bound and count of inspected boxes, or fail closed.

    When a threshold is given, every box must clear it. Otherwise find a
    lower bound within 1e-4 of the minimum by maintaining an incumbent.
    """
    left = np.asarray(lower, dtype=float)[None, :]
    right = np.asarray(upper, dtype=float)[None, :]
    if not np.all(left <= right):
        raise ValueError("inconsistent interval")
    count, least, best = 0, np.inf, np.inf
    for _ in range(120):
        new_left, new_right = [], []
        for start in range(0, len(left), 256):
            a, b = left[start:start + 256], right[start:start + 256]
            center, radius = (a + b) / 2, (b - a) / 2
            count += len(center)
            corner, mid, dl, du = bounds(center, radius)
            if not (np.isfinite([corner, mid]).all() and np.isfinite([dl, du]).all()
                    and np.all(dl <= du + 1e-12)):
                raise ValueError("invalid enclosure")
            best = min(best, mid.min())
            goal = best - 1e-4 if threshold is None else threshold
            if best < goal:
                raise ValueError(f"inconclusive, sampled {best} below {goal}")
            penalty = np.maximum(abs(dl), abs(du)) * radius
            cost = np.maximum(corner, mid - penalty.sum(axis=1))
            done = cost >= goal
            if done.any():
                least = min(least, cost[done].min())
            if done.all():
                continue
            a, b, center = a[~done], b[~done], center[~done]
            # A strictly signed derivative puts the minimum on a boundary.
            pos, neg = dl[~done] > 1e-11, du[~done] < -1e-11
            face = ((pos | neg) & (a < b)).any(axis=1)
            if face.any():
                new_left.append(np.where(neg, b, a)[face])
                new_right.append(np.where(pos, a, b)[face])
            # Otherwise bisect where the derivative bound costs the most.
            if not face.all():
                pick = penalty[~done].argmax(axis=1)
                split = np.arange(a.shape[1])[None, :] == pick[:, None]
                new_left.extend([a[~face], np.where(split, center, a)[~face]])
                new_right.extend([np.where(split, center, b)[~face], b[~face]])
        if not new_left:
            return float(least), count
        if count > max_boxes:
            break
        left, right = np.concatenate(new_left), np.concatenate(new_right)
    raise ValueError(f"inconclusive after {count} boxes")


def sigmoid(x):
    """The decreasing logistic function."""
    return 1 / (1 + np.exp(x))


def edge(mid, rad):
    """Intervals enclosing sigmoid and its absolute derivative."""
    lo, hi = sigmoid(mid + rad), sigmoid(mid - rad)
    a, b = lo * (1 - lo), hi * (1 - hi)
    peak = np.where((lo <= 0.5) & (hi >= 0.5), 0.25, np.maximum(a, b))
    return lo, hi, np.minimum(a, b), peak


def multiply(a, b, c, d):
    """[a,b] times [c,d] when a is nonnegative."""
    return np.where(c > 0, c * a, c * b), np.where(d < 0, d * a, d * b)


def interval_sum(w):
    pos, neg = w.clip(min=0), w.clip(max=0)
    return lambda lo, hi: (lo @ pos + hi @ neg, hi @ pos + lo @ neg)


def band(center, radius, x):
    """One mask with log rejection odds a,b at the peak and edge rate s."""
    a, b, s = center.T[:, :, None]
    ra, rb, rs = radius.T[:, :, None]
    l1, h1, d1, u1 = edge(a - s * x, ra + abs(x) * rs)
    l2, h2, d2, u2 = edge(b + s * x, rb + abs(x) * rs)
    val = np.maximum(F, sigmoid(a - s * x) * sigmoid(b + s * x))
    lo, hi = l1 * l2, h1 * h2
    # Clamp derivative zero in the flat region. If the box intersects
    # the floor, keep both zero and the unclamped derivative.
    al, ah = d1 * l2 * (lo > F), u1 * h2 * (hi >= F)
    bl, bh = d2 * l1 * (lo > F), u2 * h1 * (hi >= F)
    # Derivatives w.r.t. a, b and s. Factor x out of the last one.
    deriv = [(-ah, -al), (-bh, -bl), (al - bh, ah - bl)]
    return val, np.maximum(F, lo), np.maximum(F, hi), deriv


def peak_bounds(w, x, count):
    """Linear functional of count masks on the peak window."""
    if count not in (1, 2):
        raise ValueError("expected one or two masks")
    add, add_x = interval_sum(w), interval_sum(w * x)

    def bounds(center, radius):
        masks = [band(center[:, i:i+3], radius[:, i:i+3], x)
                 for i in range(0, 3 * count, 3)]
        val, lo, hi, _ = masks[0]
        if count == 2:
            vb, lb, hb, _ = masks[1]
            val, lo, hi = val * vb, lo * lb, hi * hb
        deriv = []
        for i, mask in enumerate(masks):
            for j, (dl, du) in enumerate(mask[3]):
                if count == 2:
                    _, a, b, _ = masks[1 - i]
                    dl, du = multiply(a, b, dl, du)
                deriv.append((add_x if j == 2 else add)(dl, du))
        lower, upper = np.asarray(deriv).transpose(1, 2, 0)
        return add(lo, hi)[0], val @ w, lower, upper

    return bounds


def low_bounds(w, f):
    """One left edge. Parameters are the floor crossing t and rate s."""
    add = interval_sum(w)

    def bounds(center, radius):
        t, s = center.T[:, :, None]
        u, v = radius.T[:, :, None]
        mid = LOG_FLOOR + (t - f) * s
        rad = u * s + (abs(t - f) + u) * v
        lo, hi, dl, du = edge(mid, rad)
        val = np.maximum(F, sigmoid(mid))
        dl, du = dl * (lo > F), du * (hi >= F)
        dt = add(-du * (s + v), -dl * (s - v))
        ds = add(*multiply(dl, du, f - t - u, f - t + u))
        lower, upper = np.asarray([dt, ds]).transpose(1, 2, 0)
        corner = add(np.maximum(F, lo), np.maximum(F, hi))[0]
        return corner, val @ w, lower, upper

    return bounds
