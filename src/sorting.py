"""Sorting algorithms for prioritizing courier parcels.

Implements Merge Sort (primary, stable O(n log n) worst-case), Quick Sort
(O(n log n) average-case), and Insertion Sort (O(n^2) baseline) from scratch
with comparison counting and timing instrumentation.
"""

from __future__ import annotations

import time
from typing import Callable, List, Tuple

from src.models import Parcel, SortingResult

SortKey = Tuple[float, ...]


def make_parcel_key(mode: str = "priority_deadline") -> Callable[[Parcel], Tuple]:
    """Build a sort key function for courier parcel prioritization.

    Modes:
        - 'priority_deadline': priority ASC (1=Critical), deadline ASC, value DESC, parcel_id ASC
        - 'deadline_priority': deadline ASC, priority ASC, value DESC, parcel_id ASC
    """
    if mode == "priority_deadline":
        return lambda p: (p.priority, p.deadline_hours, -p.value, p.parcel_id)
    if mode == "deadline_priority":
        return lambda p: (p.deadline_hours, p.priority, -p.value, p.parcel_id)
    raise ValueError(f"Unknown sort mode: {mode}")


def merge_sort(parcels: List[Parcel], key_fn: Callable[[Parcel], Tuple]) -> Tuple[List[Parcel], int]:
    """Stable O(n log n) Merge Sort returning (sorted_list, comparison_count)."""
    comparisons = 0

    def _merge(left: List[Parcel], right: List[Parcel]) -> List[Parcel]:
        nonlocal comparisons
        merged: List[Parcel] = []
        i = 0
        j = 0
        len_l = len(left)
        len_r = len(right)
        while i < len_l and j < len_r:
            comparisons += 1
            # Use <= to preserve stability when keys are equal.
            if key_fn(left[i]) <= key_fn(right[j]):
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
        if i < len_l:
            merged.extend(left[i:])
        if j < len_r:
            merged.extend(right[j:])
        return merged

    def _sort(items: List[Parcel]) -> List[Parcel]:
        if len(items) <= 1:
            return items[:]
        mid = len(items) // 2
        left = _sort(items[:mid])
        right = _sort(items[mid:])
        return _merge(left, right)

    return _sort(parcels), comparisons


def quick_sort(parcels: List[Parcel], key_fn: Callable[[Parcel], Tuple]) -> Tuple[List[Parcel], int]:
    """In-place Hoare/Lomuto-hybrid Quick Sort on a copy using median-of-three pivot."""
    arr = parcels[:]
    comparisons = 0

    def _median_of_three(low: int, high: int) -> int:
        nonlocal comparisons
        mid = (low + high) // 2
        comparisons += 1
        if key_fn(arr[low]) > key_fn(arr[mid]):
            arr[low], arr[mid] = arr[mid], arr[low]
        comparisons += 1
        if key_fn(arr[low]) > key_fn(arr[high]):
            arr[low], arr[high] = arr[high], arr[low]
        comparisons += 1
        if key_fn(arr[mid]) > key_fn(arr[high]):
            arr[mid], arr[high] = arr[high], arr[mid]
        return mid

    def _partition(low: int, high: int) -> int:
        nonlocal comparisons
        pivot_idx = _median_of_three(low, high)
        arr[pivot_idx], arr[high] = arr[high], arr[pivot_idx]
        pivot_key = key_fn(arr[high])
        i = low - 1
        for j in range(low, high):
            comparisons += 1
            if key_fn(arr[j]) <= pivot_key:
                i += 1
                arr[i], arr[j] = arr[j], arr[i]
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        return i + 1

    def _sort(low: int, high: int) -> None:
        while low < high:
            p = _partition(low, high)
            # Tail-call optimization on the larger partition to keep recursion shallow.
            if p - low < high - p:
                _sort(low, p - 1)
                low = p + 1
            else:
                _sort(p + 1, high)
                high = p - 1

    if len(arr) > 1:
        _sort(0, len(arr) - 1)
    return arr, comparisons


def insertion_sort(parcels: List[Parcel], key_fn: Callable[[Parcel], Tuple]) -> Tuple[List[Parcel], int]:
    """Stable O(n^2) Insertion Sort baseline returning (sorted_list, comparison_count)."""
    arr = parcels[:]
    comparisons = 0
    for i in range(1, len(arr)):
        current = arr[i]
        current_key = key_fn(current)
        j = i - 1
        while j >= 0:
            comparisons += 1
            if key_fn(arr[j]) > current_key:
                arr[j + 1] = arr[j]
                j -= 1
            else:
                break
        arr[j + 1] = current
    return arr, comparisons


SORTING_ALGORITHMS = {
    "merge_sort": merge_sort,
    "quick_sort": quick_sort,
    "insertion_sort": insertion_sort,
}


def sort_parcels(
    parcels: List[Parcel],
    algorithm: str = "merge_sort",
    mode: str = "priority_deadline",
) -> SortingResult:
    """Sort parcels using the requested algorithm and return telemetry."""
    if algorithm not in SORTING_ALGORITHMS:
        raise ValueError(
            f"Unsupported sorting algorithm '{algorithm}'. Choose from: {list(SORTING_ALGORITHMS)}"
        )

    key_fn = make_parcel_key(mode)
    sort_fn = SORTING_ALGORITHMS[algorithm]

    start = time.perf_counter()
    sorted_list, comparisons = sort_fn(parcels, key_fn)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return SortingResult(
        algorithm=algorithm,
        sorted_parcels=sorted_list,
        comparisons=comparisons,
        runtime_ms=elapsed_ms,
    )
