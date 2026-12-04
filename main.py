"""CLI entrypoint for the Intelligent Courier Planning System."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from src.benchmarks import run_all_benchmarks
from src.data_loader import generate_synthetic_dataset, load_dataset, save_dataset
from src.models import CourierPlan
from src.planner import CourierPlanner
from src.visualizer import (
    plot_delivery_route,
    plot_dp_and_packing,
    plot_runtime_comparison,
    plot_tsp_optimization_comparison,
    render_terminal_screenshot,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def format_plan_report(plan: CourierPlan, show_dp_table: bool = False) -> str:
    """Format a human-readable, structured execution trace for Phases 2, 3, and 5."""
    lines: List[str] = []
    sort_res = plan.sorting_result
    pack_res = plan.packing_result
    route_res = plan.route_result

    lines.append("=" * 88)
    lines.append(f"INTELLIGENT COURIER PLANNING SYSTEM  |  Dataset: {plan.dataset_name}")
    lines.append("=" * 88)

    lines.append("")
    lines.append("[PHASE 2A] PARCEL PRIORITIZATION (Sorting)")
    lines.append(
        f"Algorithm: {sort_res.algorithm}  |  Comparisons: {sort_res.comparisons}  |  "
        f"Runtime: {sort_res.runtime_ms:.4f} ms"
    )
    lines.append("-" * 88)
    lines.append(
        f"{'Rank':<5}{'ID':<7}{'Priority':<10}{'Deadline(h)':<13}{'Weight(kg)':<12}"
        f"{'Value':<8}{'Dest':<7}{'Item'}"
    )
    lines.append("-" * 88)
    for idx, p in enumerate(sort_res.sorted_parcels, start=1):
        lines.append(
            f"{idx:<5}{p.parcel_id:<7}P{p.priority:<9}{p.deadline_hours:<13.1f}"
            f"{p.weight:<12}{p.value:<8}{p.destination:<7}{p.description}"
        )

    lines.append("")
    lines.append("[PHASE 2B] BOX FILLING OPTIMIZATION (0/1 Knapsack Dynamic Programming)")
    lines.append(
        f"Vehicle Capacity: {pack_res.capacity} kg  |  Packed Weight: {pack_res.total_weight} kg "
        f"({pack_res.utilization_pct:.1f}%)  |  Total Value: {pack_res.total_value}  |  "
        f"Runtime: {pack_res.runtime_ms:.4f} ms"
    )
    lines.append("-" * 88)
    selected_ids = {p.parcel_id for p in pack_res.selected_parcels}
    for p in sort_res.sorted_parcels:
        status = "SELECTED" if p.parcel_id in selected_ids else "DEFERRED"
        lines.append(
            f"  [{status:<8}] {p.parcel_id} -> {p.destination} | w={p.weight:>2} kg | "
            f"val={p.value:>3} | P{p.priority} ({p.deadline_hours:.1f}h) | {p.description}"
        )

    if show_dp_table:
        lines.append("")
        lines.append("DP Table Snapshot (rows = parcel prefix 0..n, cols = capacity 0..W):")
        dp = pack_res.dp_table
        col_indices = list(range(0, pack_res.capacity + 1))
        if len(col_indices) > 26:
            # Sample columns cleanly when capacity is large.
            step = max(1, pack_res.capacity // 15)
            col_indices = list(range(0, pack_res.capacity + 1, step))
            if col_indices[-1] != pack_res.capacity:
                col_indices.append(pack_res.capacity)
        header = "i\\w  |" + "".join(f"{w:>4}" for w in col_indices)
        lines.append(header)
        lines.append("-" * len(header))
        for i, row in enumerate(dp):
            label = "   0" if i == 0 else sort_res.sorted_parcels[i - 1].parcel_id[:4]
            vals = "".join(f"{row[w]:>4}" for w in col_indices)
            lines.append(f"{label:<5}|" + vals)

    lines.append("")
    lines.append("[PHASE 3] ROUTE MAKER & GRAPH PROCESSING (Dijkstra + Nearest-Neighbor TSP)")
    lines.append(
        f"Depot: {route_res.depot_id}  |  Required Delivery Stops ({len(route_res.required_stops)}): "
        f"{', '.join(route_res.required_stops)}"
    )
    lines.append(
        f"Dijkstra APSP Runtime: {route_res.dijkstra_runtime_ms:.4f} ms  |  "
        f"Nearest-Neighbor TSP Runtime: {route_res.tsp_runtime_ms:.4f} ms"
    )
    lines.append("-" * 88)
    lines.append("Pairwise Shortest Paths Used Along Tour:")
    for leg_idx, leg in enumerate(route_res.legs, start=1):
        path_str = " -> ".join(leg.road_path)
        lines.append(
            f"  Leg {leg_idx}: {leg.from_stop} -> {leg.to_stop}  |  "
            f"Dist: {leg.distance:>6.2f} km  |  Road Path: {path_str}"
        )
    lines.append("-" * 88)
    lines.append(f"Final Ordered Stop Sequence : {' -> '.join(route_res.stop_sequence)}")
    lines.append(f"Expanded Road-by-Road Path  : {' -> '.join(route_res.expanded_road_path)}")
    lines.append(f"Total Route Length (NN TSP) : {route_res.total_distance:.2f} km")
    if route_res.optimized_stop_sequence is not None and route_res.optimized_distance is not None:
        lines.append(
            f"2-Opt Refined Sequence      : {' -> '.join(route_res.optimized_stop_sequence)} "
            f"({route_res.optimized_distance:.2f} km, +{route_res.two_opt_runtime_ms:.4f} ms)"
        )

    lines.append("")
    lines.append("Summary:")
    lines.append(
        f"  Parcels Packed: {len(pack_res.selected_parcels)}/{len(sort_res.sorted_parcels)}  |  "
        f"Weight: {pack_res.total_weight}/{pack_res.capacity} kg  |  "
        f"Optimal Value: {pack_res.total_value}  |  "
        f"Total Route: {route_res.total_distance:.2f} km  |  "
        f"End-to-End Runtime: {plan.total_runtime_ms:.4f} ms"
    )
    lines.append("=" * 88)
    return "\n".join(lines)


def ensure_standard_datasets(datasets_dir: Path) -> None:
    """Create medium and large sample JSON datasets deterministically if missing."""
    medium_path = datasets_dir / "medium_courier.json"
    if not medium_path.exists():
        name, cap, depot, parcels, graph = generate_synthetic_dataset(
            dataset_name="medium_courier",
            num_nodes=25,
            num_parcels=40,
            vehicle_capacity=90,
            seed=2026,
        )
        save_dataset(medium_path, name, cap, depot, parcels, graph)

    large_path = datasets_dir / "large_courier.json"
    if not large_path.exists():
        name, cap, depot, parcels, graph = generate_synthetic_dataset(
            dataset_name="large_courier",
            num_nodes=80,
            num_parcels=150,
            vehicle_capacity=250,
            seed=4048,
        )
        save_dataset(large_path, name, cap, depot, parcels, graph)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Intelligent Courier Planning System (Sorting + 0/1 Knapsack DP + Dijkstra + TSP)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(PROJECT_ROOT / "datasets" / "small_courier.json"),
        help="Path to input JSON dataset (default: datasets/small_courier.json)",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=None,
        help="Optional override for vehicle weight capacity (kg)",
    )
    parser.add_argument(
        "--sort-algo",
        choices=["merge_sort", "quick_sort", "insertion_sort"],
        default="merge_sort",
        help="Sorting algorithm for parcel prioritization",
    )
    parser.add_argument(
        "--show-dp-table",
        action="store_true",
        help="Print the 0/1 Knapsack DP table snapshot",
    )
    parser.add_argument(
        "--run-benchmarks",
        action="store_true",
        help="Run Phase 4 performance benchmarks across dataset scales",
    )
    parser.add_argument(
        "--generate-charts",
        action="store_true",
        help="Generate all PNG charts, route map, and rendered terminal screenshot",
    )
    parser.add_argument(
        "--save-trace",
        type=str,
        default=None,
        help="Optional file path to save the CLI execution trace",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets_dir = PROJECT_ROOT / "datasets"
    ensure_standard_datasets(datasets_dir)

    name, capacity, depot_id, parcels, graph = load_dataset(args.dataset)
    if args.capacity is not None:
        capacity = args.capacity

    planner = CourierPlanner(sort_algorithm=args.sort_algo, enable_two_opt=True)
    plan = planner.plan(
        dataset_name=name,
        parcels=parcels,
        graph=graph,
        depot_id=depot_id,
        vehicle_capacity=capacity,
    )

    report = format_plan_report(plan, show_dp_table=args.show_dp_table)
    print(report)

    if args.save_trace:
        trace_path = Path(args.save_trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(report + "\n", encoding="utf-8")

    benchmark_data = None
    if args.run_benchmarks or args.generate_charts:
        benchmark_data = run_all_benchmarks(PROJECT_ROOT / "outputs" / "benchmarks", trials=3)
        print("\n[PHASE 4] Benchmark Summary Saved -> outputs/benchmarks/benchmark_summary.csv")

    if args.generate_charts:
        charts_dir = PROJECT_ROOT / "outputs" / "charts"
        screenshots_dir = PROJECT_ROOT / "outputs" / "screenshots"

        plot_dp_and_packing(plan, charts_dir / "dp_heatmap_and_packing.png")
        plot_delivery_route(graph, plan, charts_dir / "delivery_route_map.png")
        if benchmark_data is not None:
            plot_runtime_comparison(benchmark_data, charts_dir / "runtime_comparison.png")
            plot_tsp_optimization_comparison(
                benchmark_data, charts_dir / "tsp_optimization_comparison.png"
            )
        render_terminal_screenshot(report, screenshots_dir / "cli_execution_trace.png")
        print(f"Generated charts in {charts_dir} and screenshot in {screenshots_dir}")


if __name__ == "__main__":
    main()
