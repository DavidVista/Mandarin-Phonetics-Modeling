"""Exact same-mask agreement counts from saved distance matrices."""
from __future__ import annotations

import math
import numpy as np


def _ordered_counts(reference, values, tolerance):
    """Count concordances, discordances and model ties in O(n log n)."""
    order = np.argsort(reference, kind="stable")
    ref = np.asarray(reference)[order].tolist()
    observed = np.asarray(values)[order].tolist()
    coordinates = sorted(set(observed))
    ranks = {value: i + 1 for i, value in enumerate(coordinates)}
    tree = [0] * (len(coordinates) + 1)

    def prefix(index):
        total = 0
        while index:
            total += tree[index]
            index -= index & -index
        return total

    eligible = wins = losses = ties = 0
    for current, value in enumerate(observed):
        while eligible < current and ref[current] - ref[eligible] > tolerance:
            index = ranks[observed[eligible]]
            while index < len(tree):
                tree[index] += 1
                index += index & -index
            eligible += 1
        # Use difference comparisons, matching the estimator's floating-point
        # tolerance semantics rather than rounding the observations into bins.
        low, high = 0, len(coordinates)
        while low < high:
            middle = (low + high) // 2
            if value - coordinates[middle] > tolerance:
                low = middle + 1
            else:
                high = middle
        win = prefix(low)
        low, high = 0, len(coordinates)
        while low < high:
            middle = (low + high) // 2
            if coordinates[middle] - value > tolerance:
                high = middle
            else:
                low = middle + 1
        loss = eligible - prefix(low)
        wins += win
        losses += loss
        ties += eligible - win - loss
    return wins, losses, ties


def same_mask_records(components, distances, systems, tolerance):
    """Reconstruct weighted 000/Others metrics against the first system (DIMSIM)."""
    from .reference_geometry import component_masks
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Agreement tolerance must be finite and nonnegative")
    masks = component_masks(components)
    distances = np.asarray(distances, dtype=float)
    n = len(components)
    if not systems or systems[0] != "DIMSIM" or np.count_nonzero(masks == 7) != n:
        raise ValueError("Same-mask reconstruction requires DIMSIM first and unique component triples")
    if distances.shape != (len(systems), n, n) or not np.isfinite(distances[:, ~np.eye(n, dtype=bool)]).all():
        raise ValueError("Invalid same-mask distance inventory")
    counts = np.zeros((7, len(systems), 3), dtype=np.int64)
    for anchor in range(n):
        for mask in range(7):
            candidates = np.flatnonzero(masks[anchor] == mask)
            if len(candidates) < 2:
                continue
            reference = distances[0, anchor, candidates]
            ordered = np.sort(reference).tolist()
            eligible = total = 0
            for current, value in enumerate(ordered):
                while eligible < current and value - ordered[eligible] > tolerance:
                    eligible += 1
                total += eligible
            counts[mask, 0, 0] += total
            for index in range(1, len(systems)):
                counts[mask, index] += _ordered_counts(reference, distances[index, anchor, candidates], tolerance)
    rows = []
    for metric, selected in (("same-mask", counts.sum(axis=0)), ("same-mask-000", counts[0]),
                             ("same-mask-others", counts[1:].sum(axis=0))):
        for system, (wins, losses, ties) in zip(systems, selected):
            total = int(wins + losses + ties)
            rows.append(dict(system=system, seed=None, metric=metric,
                             value=float((wins + .5 * ties) / total) if total else None,
                             comparisons=total, wins=int(wins), losses=int(losses), model_ties=int(ties)))
    return rows
