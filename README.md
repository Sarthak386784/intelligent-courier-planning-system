# Intelligent Courier Planning System (Algorithms Capstone)

An integrated Python application that simulates an intelligent courier dispatch and routing planner by combining **Merge Sort** (with Quick Sort & Insertion Sort comparisons), **0/1 Knapsack Dynamic Programming**, **Dijkstra's Shortest-Path Algorithm**, and **Nearest-Neighbor TSP Approximation** (with **2-Opt** refinement).

---

## Project Structure

```text
intelligent-courier-capstone/
├── main.py                              # CLI entrypoint for planning, benchmarks, and charts
├── README.md                            # Project overview and execution guide
├── docs/
│   ├── PHASE1_DESIGN.md                 # Phase 1 problem design, data schema, & complexity analysis
│   └── FINAL_REPORT.md                  # Complete Phase 1-5 capstone report
├── src/
│   ├── __init__.py
│   ├── models.py                        # Parcel, DeliveryPoint, Edge, and Result dataclasses
│   ├── sorting.py                       # Merge Sort, Quick Sort, and Insertion Sort implementations
│   ├── knapsack.py                      # 0/1 Knapsack Dynamic Programming solver + backtracking
│   ├── graph_routing.py                 # CityGraph, Dijkstra APSP, Nearest-Neighbor TSP, 2-Opt
│   ├── planner.py                       # End-to-end CourierPlanner orchestrator
│   ├── data_loader.py                   # JSON dataset loader/saver & synthetic benchmark generator
│   ├── benchmarks.py                    # Phase 4 scaling & sorting comparison suite
│   └── visualizer.py                    # Matplotlib & Pillow chart/route/screenshot generators
├── datasets/
│   ├── small_courier.json               # 10-parcel, 8-node reference dataset (cap = 25 kg)
│   ├── medium_courier.json              # 40-parcel, 25-node dataset (cap = 90 kg)
│   └── large_courier.json               # 150-parcel, 80-node dataset (cap = 250 kg)
├── tests/
│   └── test_courier_system.py           # Unit & integration test suite (unittest)
└── outputs/
    ├── benchmarks/                      # benchmark_results.json & benchmark_summary.csv
    ├── charts/                          # DP heatmap, route map, runtime & TSP charts
    ├── screenshots/                     # Rendered CLI execution screenshot PNG
    └── traces/                          # Saved stdout execution trace (.txt)
```

---

## Quick Start & Execution Steps

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.11.6)
- `matplotlib`, `numpy`, `Pillow` (used only for charts and trace screenshots; all core algorithms use pure Python standard library)

### 2. Run the Unit & Integration Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Launch the Interactive Browser Dashboard
```bash
python web_app.py
```
This opens `http://127.0.0.1:8000` in your default browser with an interactive city route map, parcel table, DP table snapshot, and Phase 4 benchmark tables (pure Python standard library, no extra web framework needed).

### 4. Run the Courier Planner CLI on the Reference Dataset
```bash
python main.py --show-dp-table
```

### 4. Run Full Pipeline + Phase 4 Benchmarks + Charts + Trace Screenshot
```bash
python main.py --show-dp-table --run-benchmarks --generate-charts --save-trace outputs/traces/sample_run_trace.txt
```

### 5. Run on Medium or Large Datasets (or Override Capacity / Sorting Algorithm)
```bash
python main.py --dataset datasets/medium_courier.json --sort-algo merge_sort
python main.py --dataset datasets/large_courier.json --capacity 200 --sort-algo quick_sort
```

---

## Visual Outputs & Sample Results (`small_courier.json`)

- **Sorted & Packed**: `6 / 10` parcels selected (`P002, P001, P008, P010, P004, P007`), **25 / 25 kg (100.0% utilization)**, optimal total value **395**.
- **Ordered Delivery Tour (NN TSP)**: `D0 -> N1 -> N6 -> N5 -> N3 -> N2 -> D0` (**39.70 km**; **37.40 km** with 2-Opt).
- **Expanded Road Path**: `D0 -> N1 -> N6 -> N5 -> N4 -> N3 -> N2 -> N1 -> D0`.

| Packing & DP Table | Ordered Delivery Route |
| :---: | :---: |
| ![DP Heatmap and Packing](outputs/charts/dp_heatmap_and_packing.png) | ![Delivery Route Map](outputs/charts/delivery_route_map.png) |

| Runtime Scaling & Sorting Comparison | NN vs. 2-Opt Route Quality |
| :---: | :---: |
| ![Runtime Comparison](outputs/charts/runtime_comparison.png) | ![TSP Optimization Comparison](outputs/charts/tsp_optimization_comparison.png) |

### Terminal Execution Trace Screenshot
![CLI Execution Trace](outputs/screenshots/cli_execution_trace.png)
