"""0/1 Knapsack Dynamic Programming solver for courier vehicle loading."""

from __future__ import annotations

import time
from typing import List

from src.models import PackingResult, Parcel


def solve_knapsack_dp(parcels: List[Parcel], capacity: int) -> PackingResult:
    """Select the optimal parcel subset maximizing total value within weight capacity.

    Uses bottom-up 2D Dynamic Programming (O(n * W) time and space) so the full DP
    table is preserved for verification, heatmap visualization, and Phase 2 evidence.
    """
    if capacity < 0:
        raise ValueError(f"Vehicle capacity cannot be negative, got {capacity}")

    start = time.perf_counter()
    n = len(parcels)

    if n == 0 or capacity == 0:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PackingResult(
            capacity=capacity,
            selected_parcels=[],
            excluded_parcels=parcels[:],
            total_weight=0,
            total_value=0,
            utilization_pct=0.0,
            dp_table=[[0] * (capacity + 1) for _ in range(n + 1)],
            runtime_ms=elapsed_ms,
        )

    dp: List[List[int]] = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        parcel = parcels[i - 1]
        w_i = parcel.weight
        v_i = parcel.value
        prev_row = dp[i - 1]
        curr_row = dp[i]
        for w in range(capacity + 1):
            if w_i <= w:
                include_val = prev_row[w - w_i] + v_i
                exclude_val = prev_row[w]
                curr_row[w] = include_val if include_val > exclude_val else exclude_val
            else:
                curr_row[w] = prev_row[w]

    # Reconstruct selected parcels by walking backward through the DP table.
    selected_flags = [False] * n
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected_flags[i - 1] = True
            w -= parcels[i - 1].weight

    selected_parcels = [parcels[i] for i in range(n) if selected_flags[i]]
    excluded_parcels = [parcels[i] for i in range(n) if not selected_flags[i]]

    total_weight = sum(p.weight for p in selected_parcels)
    total_value = dp[n][capacity]
    utilization_pct = (total_weight / capacity) * 100.0 if capacity > 0 else 0.0
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return PackingResult(
        capacity=capacity,
        selected_parcels=selected_parcels,
        excluded_parcels=excluded_parcels,
        total_weight=total_weight,
        total_value=total_value,
        utilization_pct=utilization_pct,
        dp_table=dp,
        runtime_ms=elapsed_ms,
    )
