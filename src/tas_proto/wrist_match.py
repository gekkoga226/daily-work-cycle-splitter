"""Match fixed-camera reaches against the stationary-hand null model."""
import numpy as np
from numba import njit

from .cycle_paths import minima


def wrist_profile(signal):
    """Return repeatable hand trajectories from a single occupied work zone."""
    zone = signal.x[:, 0]
    occupied = np.flatnonzero(zone > 0)
    if (signal.wrists is None or not len(occupied) or
            len(np.unique(zone[occupied])) != 1 or
            np.any(zone[occupied[0]:occupied[-1]+1] == 0) or
            np.any((zone == 0) & ~np.isfinite(signal.wrists).any(axis=(1, 2)))):
        return None

    # Bound the work per trial for a full shift, preserving short reaches at
    # the native sampling rate for short templates.
    n = min(48, len(signal.times))
    if n < 4:
        return None
    phases = (np.arange(n) + .5) / n
    ref = signal.wrists[(phases * len(zone)).astype(int)].copy()
    valid = np.isfinite(ref).all(axis=2)
    if np.any(valid.sum(axis=0) < max(4, .65*n)):
        return None
    center = np.nanmean(ref, axis=0)
    baseline = np.sum((ref-center)**2, axis=2)
    variance = np.nanmean(baseline, axis=0)
    # Exclude static hands and channels dominated by sample-to-sample jitter.
    steps = np.sum(np.diff(ref, axis=0)**2, axis=2)
    if not np.isfinite(steps).any(axis=0).all():
        return None
    active = variance > np.maximum(1e-10, np.nanmedian(steps, axis=0))
    if not active.any():
        return None
    return phases, ref[:, active], baseline[:, active], active


def phase_motion(ref):
    """Center each moving half at its own mean so a partial reach cannot
    borrow evidence from a stationary lead-in. Quiet halves need no motion."""
    shape = np.zeros_like(ref)
    for section in (slice(0, len(ref)//2), slice(len(ref)//2, None)):
        for hand in range(ref.shape[1]):
            xy = ref[section, hand]
            valid = np.isfinite(xy).all(axis=1)
            steps = np.diff(xy, axis=0)
            steps = steps[np.isfinite(steps).all(axis=1)]
            if valid.sum() < 3 or not len(steps):
                continue
            centered = xy[valid] - xy[valid].mean(axis=0)
            if np.mean(np.sum(centered**2, axis=1)) > np.median(np.sum(steps**2, axis=1)):
                shape[section, hand][valid] = centered
    return shape


@njit
def scan(query, phases, ref, baseline, shape, lengths):
    """Keep the best duration at each start. Missing points earn the null fit."""
    n, hands = baseline.shape
    scores = np.full(len(query), -np.inf)
    best_lengths = np.zeros(len(query), np.int64)
    halves = np.zeros((len(query), 2))
    for length in lengths:
        offsets = (phases * length).astype(np.int64)
        for start in range(len(query)-length+1):
            fit = 0.
            half_gain = np.zeros(2)
            half_energy = np.zeros(2)
            motion_gain = np.zeros(2)
            for hand in range(hands):
                error, energy = 0., 0.
                supported, expected = 0, 0
                for i in range(n):
                    null = baseline[i, hand]
                    if not np.isfinite(null):
                        continue
                    expected += 1
                    xy = query[start+offsets[i], hand]
                    residual = null
                    half = int(i >= n//2)
                    sx, sy = shape[i, hand]
                    power = sx*sx + sy*sy
                    if np.isfinite(xy[0]) and np.isfinite(xy[1]):
                        supported += 1
                        dx, dy = xy[0]-ref[i, hand, 0], xy[1]-ref[i, hand, 1]
                        residual = dx*dx + dy*dy
                        # Reduction in squared error over a hand held at the
                        # reference half's mean. Missing probes earn no gain.
                        motion_gain[half] += power + 2*(dx*sx + dy*sy)
                    error += residual
                    energy += null
                    half_gain[half] += null-residual
                    half_energy[half] += null
                if supported < .65 * expected:
                    fit = -np.inf
                    break
                fit += (1 - error/energy) / hands
            if fit > scores[start] and np.min(motion_gain) >= 0.:
                scores[start] = fit
                best_lengths[start] = length
                for half in range(2):
                    halves[start, half] = max(0., half_gain[half]/max(half_energy[half], 1e-12))
    return scores, best_lengths, halves


def wrist_paths(profile, target, duration, ratios):
    phases, ref, baseline, active = profile
    nominal = duration * target.fps
    low = max(1, int(np.ceil(nominal*ratios[0]-1e-8)))
    high = min(len(target.times), int(np.floor(nominal*ratios[1]+1e-8)))
    if high < low:
        return
    # One sample of relative phase resolution per template probe.
    lengths = np.unique(np.rint(np.r_[np.linspace(low, high, min(len(ref)+1, high-low+1)),
                                      np.clip(round(nominal), low, high)]).astype(np.int64))
    scores, lengths, halves = scan(target.wrists[:, active], phases, ref, baseline,
                                   phase_motion(ref), lengths)
    for start in minima(-scores, 1):
        if scores[start] >= .5:
            yield start, start + lengths[start], scores[start], halves[start]
