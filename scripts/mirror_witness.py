"""Separating directions for the trimmed SI-SNR of a family of FFT gains.

A witness excludes an entire set of responses at a requested threshold.
Finding a direction is numerical optimization. Verification only needs the
direction, orthogonality, and minimization of a single linear expression.
Failure to find a witness is inconclusive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from carrier.config import SIGNAL
from carrier.metrics import trim_edges
from scripts.mirror_pairs import episode_data, projection_weights, weights

MARGIN = 1e-5


@dataclass
class Region:
    lower: np.ndarray
    upper: np.ndarray
    rising: tuple[int, int] | None = None

    def check(self):
        if not (np.isfinite([self.lower, self.upper]).all() and
                np.all(self.lower > 0) and np.all(self.upper >= self.lower)):
            raise ValueError("inconsistent response bounds")
        if self.rising:
            i, j = self.rising
            if not 0 <= i < j <= len(self.lower):
                raise ValueError("invalid monotone interval")
            for a in (self.lower, self.upper):
                if not (a[i:j] == a[i]).all():
                    raise ValueError("monotone interval needs constant bounds")

    def minimizing_gains(self, w):
        """Linear minima occur at box corners or a single upward step."""
        h = np.where(w < 0, self.upper, self.lower)
        if self.rising:
            i, j = self.rising
            # One vertex per suffix, including the empty suffix.
            cost = np.r_[np.cumsum(w[i:j][::-1])[::-1], 0.0]
            k = i + int(cost.argmin())
            h[i:k] = self.lower[i]
            h[k:j] = self.upper[i]
        return h


def project(v, d, region):
    """Project onto the cone of scaled allowed gains in energy coordinates.

    For a given common scale the solution clips each entry to its interval.
    Find a scale by bisection of the derivative of squared distance. Any
    approximation error here affects witness discovery only.
    """
    if region.rising:
        from scipy.optimize import isotonic_regression

        i, j = region.rising
        v = v.copy()
        v[i:j] = d[i:j] * isotonic_regression(v[i:j] / d[i:j], weights=d[i:j]**2).x
    low, high = d * region.lower, d * region.upper
    a, b = 0.0, 2 * np.linalg.norm(v) / np.linalg.norm(low)
    for _ in range(38):
        scale = (a + b) * 0.5
        z = np.clip(v, scale * low, scale * high)
        if (z - v) @ z <= 0:
            a = scale
        else:
            b = scale
    return np.clip(v, a * low, a * high)


class Problem:
    """One walk-dev input and a positive or negative target correlation."""

    def __init__(self, seed, gap):
        _, x, s, cap = next(episode_data(seed, seed + 1))
        self.x, self.n, self.cap = x, len(x), cap
        self.X = np.fft.rfft(x)
        self.d = np.sqrt(weights(self.n)) * abs(self.X)
        if self.d.min() <= 0 or self.n % 2:
            raise ValueError("need nonzero spectral bins and an even record length")
        self.f = np.fft.rfftfreq(self.n, 1 / SIGNAL.fs)
        self.peak = int(np.argmax(abs(np.fft.rfft(s))))
        self.carrier = int(np.argmax(abs(self.X)))
        self.t = trim_edges(s) / np.linalg.norm(trim_edges(s))
        self.tau = 10**(-(cap - gap) / 20)

    def forward(self, z):
        return trim_edges(np.fft.irfft(self.X * (z / self.d), n=self.n))

    def adjoint(self, y):
        return projection_weights(self.X, y, self.n) / self.d

    def positive(self, region, steps, *, search):
        """Fit a scaled output to t, trying its residual as a separating axis."""
        region.check()
        z = last = np.zeros_like(self.d)
        for k in range(1, steps + 1):
            p = project(z + self.adjoint(self.t - self.forward(z)), self.d, region)
            z = p + ((k - 1) / (k + 2)) * (p - last)
            last = p
            if not search and k < steps:
                continue
            y = self.forward(p)
            q = y - (y @ self.t) * self.t
            q -= (q @ self.t) * self.t
            q *= (1 - 1e-8) / max(np.linalg.norm(q), 1e-14)
            if not search:
                return q, k
            w = projection_weights(self.X, q - self.tau * self.t, self.n)
            if w @ region.minimizing_gains(w) > 2 * MARGIN:
                return q, k
        return None

    def negative(self):
        """Build a witness for the opposite target sign by isolating one bin.

        A maps energy coordinates to the full waveform, with orthonormal
        columns. B denotes its discarded rows. Apply (I - B.T B)^(-1) to a
        unit vector via a small regularized solve on the discarded samples.
        Only the separately checked inequality matters, so the inverse need
        not be exact.
        """
        n, t = self.n, self.t
        m = (n - len(t)) // 2
        edge = np.r_[0:m, n-m:n]
        impulse = np.zeros_like(self.d)
        impulse[self.peak] = 1
        phase = self.X / abs(self.X)
        kernel = np.fft.irfft(phase**2, n=n)
        # B B.T = (I + K) / 2, where K[i,j] = kernel[(i+j) % n].
        mat = (0.5 + 1e-6) * np.eye(len(edge)) - 0.5 * kernel[np.add.outer(edge, edge) % n]
        wave = np.fft.irfft(self.X / self.d * impulse, n=n)
        pad = np.zeros(n)
        pad[edge] = np.linalg.solve(mat, wave[edge])
        correction = weights(n) * ((self.X / self.d) * np.fft.rfft(pad).conj()).real
        p = self.forward(impulse + correction)
        return self.tau * (p / (p @ t) - t)

    def coefficients(self, q, sign=1):
        """Validate the axis and compute its linear form with a full FFT."""
        if sign not in (-1, 1) or q.shape != self.t.shape or not np.isfinite(q).all():
            raise ValueError("invalid witness")
        if np.linalg.norm(q) > 1 or abs(q @ self.t) > 1e-11:
            raise ValueError("expected a unit-ball vector perpendicular to the target")
        v = q - sign * self.tau * self.t
        pad = np.zeros(self.n)
        trim_edges(pad)[:] = v
        # Use both halves of the complex spectrum independently of the search.
        coeff = (np.fft.fft(self.x) * np.fft.fft(pad).conj()).real / self.n
        w = coeff[:self.n // 2 + 1].copy()
        w[1:-1] += coeff[:self.n // 2:-1]
        return v, w

    def verify(self, q, region, sign):
        """Check the time-domain value at the response minimizing this form."""
        region.check()
        v, w = self.coefficients(q, sign)
        h = region.minimizing_gains(w)
        applied = trim_edges(np.fft.irfft(self.X * h, n=self.n))
        minimum = float(v @ applied)
        if not minimum > MARGIN or abs(minimum - w @ h) > 1e-9:
            raise ValueError("insufficient separation or inconsistent projection")
        return minimum
