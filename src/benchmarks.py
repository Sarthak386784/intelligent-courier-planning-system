"""Performance benchmarking suite for Phase 4 evaluation."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from src.data_loader import generate_synthetic_dataset
from src.planner import CourierPlanner
from src.sorting import sort_parcels


PIPELINE_SCALES = [
    {"label": "XS (10p / 8n)", "parcels": 10, "nodes": 8, "capacity": 25},
    {"label": "S (25p / 15n)", "parcels": 25, "nodes": 15, "capacity": 60},
    {"label": "M (50p / 25n)", "parcels": 50, "nodes": 25, "capacity": 100},
    {"label": "L (100p / 50n)", "parcels": 100, "nodes": 50, "capacity": 180},
    {"label": "XL (200p / 80n)", "parcels": 200, "nodes": 80, "capacity": 300},
    {"label": "XXL (400p / 120n)", "parcels": 400, "nodes": 120, "capacity": 500},
]

SORT_BENCHMARK_SIZES = [50, 150, 400, 800, 1500]


def run_pipeline_benchmarks(trials: int = 3) -> List[Dict[str, Any]]:
    """Measure step-by-step runtime and TSP route quality across scaling datasets."""
    results: List[Dict[str, Any]] = []
    planner = CourierPlanner(sort_algorithm="merge_sort", enable_two_opt=True)

    for idx, cfg in enumerate(PIPELINE_SCALES):
        _, capacity, depot_id, parcels, graph = generate_synthetic_dataset(
            dataset_name=cfg["label"],
            num_nodes=cfg["nodes"],
            num_parcels=cfg["parcels"],
            vehicle_capacity=cfg["capacity"],
            seed=100 + idx,
        )

        sort_times: List[float] = []
        dp_times: List[float] = []
        dijkstra_times: List[float] = []
        tsp_times: List[float] = []
        two_opt_times: List[float] = []
        total_times: List[float] = []
        last_plan = None

        for _ in range(trials):
            plan = planner.plan(
                dataset_name=cfg["label"],
                parcels=parcels,
                graph=graph,
                depot_id=depot_id,
                vehicle_capacity=capacity,
            )
            last_plan = plan
            sort_times.append(plan.sorting_result.runtime_ms)
            dp_times.append(plan.packing_result.runtime_ms)
            dijkstra_times.append(plan.route_result.dijkstra_runtime_ms)
            tsp_times.append(plan.route_result.tsp_runtime_ms)
            two_opt_times.append(plan.route_result.two_opt_runtime_ms or 0.0)
            total_times.append(plan.total_runtime_ms)

        assert last_plan is not None
        nn_dist = last_plan.route_result.total_distance
        opt_dist = last_plan.route_result.optimized_distance or nn_dist
        improvement_pct = ((nn_dist - opt_dist) / nn_dist * 100.0) if nn_dist > 0 else 0.0

        results.append(
            {
                "label": cfg["label"],
                "num_parcels": cfg["parcels"],
                "num_nodes": cfg["nodes"],
                "capacity": cfg["capacity"],
                "selected_parcels": len(last_plan.packing_result.selected_parcels),
                "required_stops": len(last_plan.route_result.required_stops),
                "sorting_ms": round(statistics.mean(sort_times), 4),
                "knapsack_dp_ms": round(statistics.mean(dp_times), 4),
                "dijkstra_ms": round(statistics.mean(dijkstra_times), 4),
                "tsp_nn_ms": round(statistics.mean(tsp_times), 4),
                "two_opt_ms": round(statistics.mean(two_opt_times), 4),
                "total_ms": round(statistics.mean(total_times), 4),
                "nn_distance": round(nn_dist, 2),
                "two_opt_distance": round(opt_dist, 2),
                "route_improvement_pct": round(improvement_pct, 2),
            }
        )

    return results


def run_sorting_benchmarks(trials: int = 3) -> List[Dict[str, Any]]:
    """Compare Merge Sort, Quick Sort, and Insertion Sort across input sizes."""
    algorithms = ["merge_sort", "quick_sort", "insertion_sort"]
    rows: List[Dict[str, Any]] = []

    for n in SORT_BENCHMARK_SIZES:
        _, _, _, parcels, _ = generate_synthetic_dataset(
            dataset_name=f"sort_{n}",
            num_nodes=25,
            num_parcels=n,
            vehicle_capacity=100,
            seed=900 + n,
        )
        entry: Dict[str, Any] = {"num_parcels": n}
        for algo in algorithms:
            times: List[float] = []
            comps = 0
            for _ in range(trials):
                res = sort_parcels(parcels, algorithm=algo)
                times.append(res.runtime_ms)
                comps = res.comparisons
            entry[f"{algo}_ms"] = round(statistics.mean(times), 4)
            entry[f"{algo}_comparisons"] = comps
        rows.append(entry)

    return rows


def run_all_benchmarks(output_dir: str | Path, trials: int = 3) -> Dict[str, Any]:
    """Execute pipeline and sorting benchmarks and persist JSON + CSV reports."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pipeline_results = run_pipeline_benchmarks(trials=trials)
    sorting_results = run_sorting_benchmarks(trials=trials)
    elapsed_s = round(time.perf_counter() - t0, 3)

    payload = {
        "trials_per_scale": trials,
        "benchmark_duration_s": elapsed_s,
        "pipeline_benchmarks": pipeline_results,
        "sorting_benchmarks": sorting_results,
    }

    json_file = out_path / "benchmark_results.json"
    with json_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    csv_file = out_path / "benchmark_summary.csv"
    if pipeline_results:
        with csv_file.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pipeline_results[0].keys()))
            writer.writeheader()
            writer.writerows(pipeline_results)

    return payload
