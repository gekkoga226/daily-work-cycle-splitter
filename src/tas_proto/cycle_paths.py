"""Subsequence DTW and sparse ordered landmark paths on a one-second grid."""
import math

import numpy as np
from numba import njit
from scipy.signal import find_peaks

from .match_signal import distance, profile_cost

SCALES = np.array([2/3, .8, 1., 1.2, 1/.7])
MAX_ANCHOR_COST = .32


@njit
def subsequence(ref, query):
    """Free starts. Steps (1,1), (2,1), (1,2) consume every reference sample."""
    m, n = len(ref), len(query)
    prev2 = np.full(n+1, np.inf)
    prev = np.zeros(n+1)
    trace = np.zeros((m+1, n+1), np.uint8)
    last_dist = np.zeros(n+1)
    for i in range(1, m+1):
        row = np.full(n+1, np.inf)
        dist = np.empty(n+1)
        dist[0] = np.inf
        for j in range(1, n+1):
            d = distance(ref[i-1], query[j-1])
            dist[j] = d
            best = prev[j-1] + d
            move = 1
            if i > 1 and prev2[j-1] + last_dist[j] + d < best:
                best = prev2[j-1] + last_dist[j] + d
                move = 2
            if j > 1 and prev[j-2] + (dist[j-1]+d)/2 < best:
                best = prev[j-2] + (dist[j-1]+d)/2
                move = 3
            row[j], trace[i,j] = best, move
        prev2, prev, last_dist = prev, row, dist
    return prev / m, trace


def minima(cost, separation):
    # Include plateaus and both recording edges. Never select unsupported peaks.
    padded = np.r_[np.inf, np.nan_to_num(cost, posinf=2.), np.inf]
    idx = find_peaks(-padded, distance=max(1, separation))[0]-1
    return idx[np.isfinite(cost[idx])]


def auto_marks(x):
    width = min(15, max(3, len(x)//12))
    bounds = np.linspace(width, len(x)-width, 9, dtype=int)
    marks = []
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        if hi <= lo:
            continue
        # Pick the most visible state change in each time stratum.
        offset = max(range(lo, hi), key=lambda k: distance(x[k-2], x[k+2])
                     if np.isfinite(x[k-2]).any() and np.isfinite(x[k+2]).any() else -1.)
        marks.append((f"mid-{i+1}", offset, width))
    return marks


def mark_specs(doc, sig, lo, hi):
    x = sig.x[lo:hi]
    mids = []
    first_width = last_width = min(15, max(3, len(x)//4))
    for mark in doc["landmarks"]:
        width = max(2, round(mark["window_sec"]*sig.fps))
        if mark["role"] == "start_anchor":
            first_width = width
        elif mark["role"] == "end_anchor":
            last_width = width
        else:
            offset = round(mark["offset_sec"]*sig.fps)
            if 0 < offset < len(x):
                mids.append((mark["id"], offset, width))
    if not mids and doc["duration_sec"] >= 900:
        mids = auto_marks(x)
    result = [("start", lo, np.arange(-2, min(first_width, len(x))))]
    for label, k, width in sorted(mids, key=lambda v: v[1]):
        offsets = np.arange(max(-k, -width//2), min(len(x)-k, (width+1)//2))
        result.append((label, lo+k, offsets))
    result.append(("end", hi, np.arange(-min(last_width, len(x)), 2)))
    return result


def anchor_cost(ref, query, at, offsets):
    positions = np.arange(len(query)+1)
    cost = profile_cost(ref, query, at, offsets, positions, SCALES)
    # When a reference boundary is a visible transition, use the two adjacent
    # observations as well as its surrounding profile to localize the change.
    if 0 < at < len(ref) and distance(ref[at-1], ref[at]) > .19:
        transition = profile_cost(ref, query, at, np.array([-1, 0]), positions, np.ones(1))
        ok = np.isfinite(transition)
        cost[ok] = .65*cost[ok] + .35*transition[ok]
    return cost


def margin(cost, k):
    neighbors = cost[max(0, k-6):k+7]
    valid = neighbors[np.isfinite(neighbors)]
    return float(np.clip(1-cost[k] + (np.median(valid)-cost[k])*.5, 0, 1))


def dtw_paths(ref, query, starts, ends, bounds):
    dist, trace = subsequence(ref, query)
    end_cost = .7*dist + .3*ends
    for end in minima(end_cost, max(2, len(ref)//12)):
        if ends[end] > MAX_ANCHOR_COST or dist[end] > .38:
            continue
        i, j = len(ref), int(end)
        path = []
        while i:
            path.append((i-1, j-1))
            move = trace[i,j]
            i -= 2 if move == 2 else 1
            j -= 2 if move == 3 else 1
        if not bounds[0] <= end-j <= bounds[1] or starts[j] > MAX_ANCHOR_COST:
            continue
        path.reverse()
        # Bounded-size witness; the DP itself uses every reference sample.
        anchors = [("dtw", a,b) for a,b in path[::max(1,len(path)//12)]]
        yield j, int(end), 1-dist[end], anchors, float(dist[end])


def landmark_paths(specs, costs, bounds):
    length = specs[-1][1]-specs[0][1]
    peaks = []
    for cost in costs:
        idx = minima(cost, max(2, length//80))
        peaks.append(idx[cost[idx] <= MAX_ANCHOR_COST])
    required = math.ceil(.7*(len(specs)-2))
    for start in peaks[0]:
        # Each node stores the best chain for that landmark/time. Skips have
        # an explicit cost; both end anchors and the minimum coverage are compulsory.
        layers = [[(int(start), 1-costs[0][start], [(0,int(start))])]]
        for i in range(1, len(specs)):
            layer = []
            ending = i == len(specs)-1
            for pos in peaks[i]:
                elapsed = pos-start
                if elapsed <= 0 or elapsed > bounds[1] or (ending and elapsed < bounds[0]):
                    continue
                best, chain = -np.inf, None
                for k, previous in enumerate(layers):
                    delta = specs[i][1]-specs[k][1]
                    if delta <= 0:
                        continue
                    for at, score, history in previous:
                        if ending and len(history)-1 < required:
                            continue
                        dt = pos-at
                        if dt <= 0 or not .5*delta-2 <= dt <= 2*delta+15:
                            continue
                        value = score + 1-costs[i][pos] - .07*abs(math.log(dt/delta))
                        if value > best:
                            best, chain = value, history
                if chain is not None:
                    layer.append((int(pos), best, chain+[(i, int(pos))]))
            layers.append(layer)
        for end, score, chain in layers[-1]:
            anchors = [(specs[i][0], specs[i][1]-specs[0][1], p) for i,p in chain]
            yield int(start), end, score/len(specs), anchors, None

