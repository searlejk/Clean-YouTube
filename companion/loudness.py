"""Perceived loudness (ITU-R BS.1770 K-weighting) for short clips, and
matching one clip's loudness to a target with a soft limiter instead of
turning the whole clip down when a peak would clip. The same measure is in
lookahead/swear-shaper.js (JS), so the extension and the companion agree.
"""
import math

import numpy as np
from scipy.signal import lfilter


def kweight(x, sr):
    """BS.1770 K-weighting: high shelf (+4 dB above ~1.7 kHz), then a ~38 Hz high-pass."""
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh, vb = 10 ** (g / 20), (10 ** (g / 20)) ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a = [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    y = lfilter(b, a, np.asarray(x, np.float64))
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    d = 1 + k / q + k * k
    return lfilter([1, -2, 1], [1, 2 * (k * k - 1) / d, (1 - k / q + k * k) / d], y)


def loudness(x, sr):
    """Loudness (LUFS-like) of the active part of a short clip: 50 ms blocks,
    25 ms hop, blocks more than 20 dB under the loudest one left out. None if silent."""
    y = kweight(x, sr)
    n, h = int(0.05 * sr), int(0.025 * sr)
    if len(y) < n:
        e = np.array([np.mean(y ** 2)]) if len(y) else np.zeros(0)
    else:
        e = np.array([np.mean(y[i:i + n] ** 2) for i in range(0, len(y) - n + 1, h)])
    if not len(e) or e.max() <= 1e-12:
        return None
    e = e[e > e.max() * 0.01]
    return -0.691 + 10 * math.log10(float(np.mean(e)))


def soft_limit(y, ceiling=0.98, knee=0.8):
    """Leaves samples under `knee` alone and bends louder ones smoothly towards `ceiling`."""
    y = np.asarray(y, np.float32).copy()
    a = np.abs(y)
    over = a > knee
    room = ceiling - knee
    y[over] = np.sign(y[over]) * (knee + room * np.tanh((a[over] - knee) / room))
    return y


def match(y, sr, target):
    """`y` scaled to `target` loudness (soft-limited). Unchanged if either is silent."""
    have = loudness(y, sr)
    if have is None or target is None:
        return np.asarray(y, np.float32)
    return soft_limit(np.asarray(y, np.float32) * 10 ** ((target - have) / 20))
