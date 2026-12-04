"""Visualization utilities for charts, route maps, DP evidence, and trace screenshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.graph_routing import CityGraph
from src.models import CourierPlan


def plot_runtime_comparison(
    benchmark_data: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Generate a two-panel figure comparing pipeline step runtimes and sorting algorithms."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pipeline_rows = benchmark_data["pipeline_benchmarks"]
    sorting_rows = benchmark_data["sorting_benchmarks"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Pipeline step runtimes across dataset scales.
    labels = [r["label"] for r in pipeline_rows]
    x = np.arange(len(labels))
    sort_ms = [r["sorting_ms"] for r in pipeline_rows]
    dp_ms = [r["knapsack_dp_ms"] for r in pipeline_rows]
    dijk_ms = [r["dijkstra_ms"] for r in pipeline_rows]
    tsp_ms = [r["tsp_nn_ms"] for r in pipeline_rows]

    ax1.plot(x, dp_ms, marker="o", linewidth=2.2, label="0/1 Knapsack DP", color="#2563eb")
    ax1.plot(x, dijk_ms, marker="s", linewidth=2.2, label="Dijkstra APSP", color="#059669")
    ax1.plot(x, sort_ms, marker="^", linewidth=2.0, label="Merge Sort", color="#d97706")
    ax1.plot(x, tsp_ms, marker="d", linewidth=2.0, label="Nearest-Neighbor TSP", color="#7c3aed")

    ax1.set_title("Pipeline Step Runtime Across Dataset Scales", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Dataset Scale (Parcels / City Nodes)", fontsize=10)
    ax1.set_ylabel("Runtime (ms)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)

    # Right panel: Sorting algorithm scaling comparison.
    n_vals = [r["num_parcels"] for r in sorting_rows]
    merge_ms = [r["merge_sort_ms"] for r in sorting_rows]
    quick_ms = [r["quick_sort_ms"] for r in sorting_rows]
    ins_ms = [r["insertion_sort_ms"] for r in sorting_rows]

    ax2.plot(n_vals, merge_ms, marker="o", linewidth=2.2, label="Merge Sort O(n log n)", color="#2563eb")
    ax2.plot(n_vals, quick_ms, marker="s", linewidth=2.2, label="Quick Sort O(n log n) avg", color="#059669")
    ax2.plot(n_vals, ins_ms, marker="^", linewidth=2.2, label="Insertion Sort O(n^2)", color="#dc2626")

    ax2.set_title("Sorting Algorithm Runtime Comparison", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Number of Parcels (n)", fontsize=10)
    ax2.set_ylabel("Runtime (ms)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=9)

    plt.tight_layout(pad=2.0)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_dp_and_packing(plan: CourierPlan, output_path: str | Path) -> Path:
    """Plot the 0/1 Knapsack DP table heatmap and selected vs. excluded parcel breakdown."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    packing = plan.packing_result
    sorted_parcels = plan.sorting_result.sorted_parcels
    dp_arr = np.array(packing.dp_table, dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Left panel: DP Table Heatmap.
    im = ax1.imshow(dp_arr, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax1.set_title(
        f"0/1 Knapsack DP Table (Max Value = {packing.total_value}, Cap = {packing.capacity} kg)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Remaining / Subproblem Weight Capacity (kg)", fontsize=10)
    ax1.set_ylabel("Sorted Parcel Prefix (i)", fontsize=10)

    row_labels = ["0 (Empty)"] + [f"{p.parcel_id} ({p.weight}kg)" for p in sorted_parcels]
    if len(row_labels) <= 16:
        ax1.set_yticks(np.arange(len(row_labels)))
        ax1.set_yticklabels(row_labels, fontsize=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Optimal Value", fontsize=9)

    # Right panel: Selected vs Excluded parcel value & weight.
    selected_ids = {p.parcel_id for p in packing.selected_parcels}
    parcel_ids = [p.parcel_id for p in sorted_parcels]
    values = [p.value for p in sorted_parcels]
    weights = [p.weight for p in sorted_parcels]
    colors = ["#16a34a" if pid in selected_ids else "#cbd5e1" for pid in parcel_ids]

    y_pos = np.arange(len(parcel_ids))
    bars = ax2.barh(y_pos, values, color=colors, edgecolor="#334155", linewidth=0.7)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{p.parcel_id} (P{p.priority}, {p.weight}kg)" for p in sorted_parcels], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Parcel Dispatch Value", fontsize=10)
    ax2.set_title(
        f"Packing Selection ({len(packing.selected_parcels)}/{len(sorted_parcels)} Parcels, "
        f"{packing.total_weight}/{packing.capacity} kg = {packing.utilization_pct:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    for bar, w in zip(bars, weights):
        ax2.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"v={int(bar.get_width())}, w={w}kg",
            va="center",
            fontsize=8,
            color="#1e293b",
        )
    ax2.set_xlim(0, max(values, default=100) * 1.28)

    # Manual legend patches.
    from matplotlib.patches import Patch

    ax2.legend(
        handles=[
            Patch(facecolor="#16a34a", edgecolor="#334155", label="Selected for Trip"),
            Patch(facecolor="#cbd5e1", edgecolor="#334155", label="Deferred (Capacity Limit)"),
        ],
        loc="lower right",
        fontsize=8.5,
    )

    plt.tight_layout(pad=2.0)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_delivery_route(
    graph: CityGraph,
    plan: CourierPlan,
    output_path: str | Path,
) -> Path:
    """Visualize the customer city graph, shortest-path legs, and TSP delivery tour."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    route = plan.route_result
    fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Draw base road network in subtle slate gray.
    for u, v, dist in graph.unique_edges():
        nu, nv = graph.nodes[u], graph.nodes[v]
        ax.plot([nu.x, nv.x], [nu.y, nv.y], color="#cbd5e1", linewidth=1.6, zorder=1)
        mx, my = (nu.x + nv.x) / 2.0, (nu.y + nv.y) / 2.0
        ax.text(
            mx,
            my,
            f"{dist:.1f}",
            fontsize=7.5,
            color="#64748b",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
            zorder=2,
        )

    # Draw ordered TSP shortest-path legs with directional arrows.
    cmap = plt.cm.plasma
    num_legs = max(1, len(route.legs))
    for leg_idx, leg in enumerate(route.legs):
        color = cmap(leg_idx / max(1, num_legs))
        for a, b in zip(leg.road_path, leg.road_path[1:]):
            na, nb = graph.nodes[a], graph.nodes[b]
            ax.annotate(
                "",
                xy=(nb.x, nb.y),
                xytext=(na.x, na.y),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.35,head_length=0.6",
                    color=color,
                    lw=2.6,
                    shrinkA=10,
                    shrinkB=10,
                ),
                zorder=3,
            )

    # Plot nodes.
    required_set = set(route.required_stops)
    stop_order_map: Dict[str, List[int]] = {}
    for order_idx, stop_id in enumerate(route.stop_sequence[1:-1], start=1):
        stop_order_map.setdefault(stop_id, []).append(order_idx)

    for nid, node in graph.nodes.items():
        if node.is_depot:
            ax.scatter(
                node.x,
                node.y,
                s=280,
                marker="*",
                color="#f59e0b",
                edgecolors="#1e293b",
                linewidths=1.2,
                zorder=5,
                label="Depot (Start/End)",
            )
            ax.text(
                node.x,
                node.y - 4.2,
                f"{nid}: {node.name}",
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                color="#0f172a",
                zorder=6,
            )
        elif nid in required_set:
            ax.scatter(
                node.x,
                node.y,
                s=170,
                marker="o",
                color="#2563eb",
                edgecolors="#ffffff",
                linewidths=1.5,
                zorder=4,
            )
            visit_nums = ",".join(str(k) for k in stop_order_map.get(nid, []))
            ax.text(
                node.x,
                node.y + 3.2,
                f"[{visit_nums}] {nid}: {node.name}",
                fontsize=8.2,
                fontweight="bold",
                ha="center",
                color="#1e3a8a",
                zorder=6,
            )
        else:
            ax.scatter(
                node.x,
                node.y,
                s=110,
                marker="o",
                color="#94a3b8",
                edgecolors="#475569",
                linewidths=1.0,
                zorder=3,
            )
            ax.text(
                node.x,
                node.y + 3.0,
                f"{nid}: {node.name} (Skipped)",
                fontsize=7.8,
                ha="center",
                color="#64748b",
                zorder=6,
            )

    seq_str = " -> ".join(route.stop_sequence)
    ax.set_title(
        f"Optimized Delivery Route ({plan.dataset_name})\n"
        f"Tour: {seq_str}  |  Total Distance: {route.total_distance:.2f} km",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("City X Coordinate (km)", fontsize=10)
    ax.set_ylabel("City Y Coordinate (km)", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.35)

    from matplotlib.lines import Line2D

    legend_items = [
        Line2D([0], [0], marker="*", color="w", label="Depot (D0)", markerfacecolor="#f59e0b", markeredgecolor="#1e293b", markersize=13),
        Line2D([0], [0], marker="o", color="w", label="Scheduled Delivery Stop", markerfacecolor="#2563eb", markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Unvisited Zone (No Selected Parcels)", markerfacecolor="#94a3b8", markersize=8),
        Line2D([0], [0], color="#7c3aed", lw=2.5, label="Planned Dijkstra + TSP Route Leg"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8.5, frameon=True)

    plt.tight_layout(pad=1.5)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_tsp_optimization_comparison(
    benchmark_data: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Compare Nearest-Neighbor TSP vs. Nearest-Neighbor + 2-Opt route distance across scales."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = benchmark_data["pipeline_benchmarks"]
    labels = [r["label"] for r in rows]
    nn_dists = [r["nn_distance"] for r in rows]
    opt_dists = [r["two_opt_distance"] for r in rows]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    b1 = ax.bar(x - width / 2, nn_dists, width, label="Nearest-Neighbor TSP", color="#6366f1")
    b2 = ax.bar(x + width / 2, opt_dists, width, label="Nearest-Neighbor + 2-Opt", color="#10b981")

    ax.set_title("Route Quality Comparison: Nearest-Neighbor vs. 2-Opt Refinement", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Dataset Scale", fontsize=10)
    ax.set_ylabel("Total Delivery Distance (km)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)

    for bar, r in zip(b2, rows):
        pct = r["route_improvement_pct"]
        if pct > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(nn_dists) * 0.015,
                f"-{pct:.1f}%",
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#047857",
            )

    ax.set_ylim(0, max(nn_dists, default=100) * 1.15)
    plt.tight_layout(pad=1.5)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def render_terminal_screenshot(trace_text: str, output_path: str | Path) -> Path:
    """Render an ASCII CLI execution trace as a clean terminal screenshot PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = trace_text.splitlines()
    # Keep screenshot crisp and readable; wrap or trim overly long lines.
    max_cols = max((len(line) for line in lines), default=80)
    max_cols = max(84, min(max_cols + 4, 128))

    try:
        font = ImageFont.truetype("consola.ttf", 14)
        title_font = ImageFont.truetype("segoeui.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    char_w = 8.4
    line_h = 19
    pad_x = 24
    pad_y = 20
    header_h = 36

    img_w = int(pad_x * 2 + max_cols * char_w)
    img_h = int(header_h + pad_y * 2 + len(lines) * line_h)

    img = Image.new("RGB", (img_w, img_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Window titlebar
    draw.rectangle([0, 0, img_w, header_h], fill=(30, 41, 59))
    draw.ellipse([14, 12, 26, 24], fill=(239, 68, 68))
    draw.ellipse([34, 12, 46, 24], fill=(245, 158, 11))
    draw.ellipse([54, 12, 66, 24], fill=(34, 197, 94))
    draw.text((84, 10), "Intelligent Courier Planning System - CLI Execution Trace", fill=(226, 232, 240), font=title_font)

    y = header_h + pad_y
    for line in lines:
        color = (226, 232, 240)
        if line.startswith("===") or line.startswith("---"):
            color = (56, 189, 248)
        elif line.startswith("[PHASE") or line.startswith("Summary"):
            color = (74, 222, 128)
        elif "SELECTED" in line or "Optimal" in line:
            color = (250, 204, 21)
        draw.text((pad_x, y), line[:max_cols], fill=color, font=font)
        y += line_h

    img.save(out)
    return out
