# Final Capstone Report: Intelligent Courier Planning System

**Course / Assessment**: Algorithms Capstone Project (100 Marks)  
**Implementation Language**: Python 3.11 (pure-Python algorithm implementations; `matplotlib`, `numpy`, and `Pillow` for visualization)  

---

## Executive Summary
This project implements an integrated **Intelligent Courier Planning System** combining four foundational algorithmic paradigms into a cohesive logistics pipeline:
1. **Merge Sort** (compared against Quick Sort and Insertion Sort) for multi-key parcel prioritization.
2. **0/1 Knapsack Dynamic Programming** for exact capacity-constrained vehicle packing.
3. **Dijkstra's Shortest-Path Algorithm** (min-heap) over an adjacency-list road graph to compute exact stop-to-stop road paths.
4. **Nearest-Neighbor TSP Approximation** (with **2-Opt** local refinement) to generate a complete depot-to-depot delivery route.

On the primary reference dataset (`small_courier.json`, 10 parcels, 8 city zones, 25 kg capacity), the pipeline packs **6/10 parcels** achieving **100.0% weight utilization (25/25 kg)** and optimal dispatch value **395**, and plans a **39.70 km** Nearest-Neighbor tour (refinable to **37.40 km** via 2-Opt) in **0.7555 ms** total execution time.

---

## Phase 1: Problem Design and Architecture
Full data schema, complexity analysis, and pipeline architecture are documented in [PHASE1_DESIGN.md](PHASE1_DESIGN.md). Key design highlights:
- **Graph Representation**: Sparse undirected weighted adjacency list (`CityGraph`) modeling `D0` (Central Depot) and customer nodes `N1..N7`.
- **Pipeline Coupling**:
  1. Merge Sort orders all parcels by `(priority ASC, deadline_hours ASC, -value ASC, parcel_id ASC)`.
  2. 0/1 Knapsack DP consumes the sorted manifest so deterministic tie-breaking favors higher-urgency parcels while guaranteeing exact maximum value for capacity $W$.
  3. Unique destination nodes of the selected parcels form the required stop set $S$.
  4. Dijkstra runs from each node in $\{D_0\} \cup S$ to compute exact shortest-path distances and road sequences.
  5. Nearest-Neighbor TSP orders $\{D_0\} \cup S$ into a closed tour starting and ending at $D_0$.

---

## Phase 2: Package Prioritization and Box Filling Evidence

### 2.1 Parcel Prioritization (`Merge Sort`, 21 comparisons, `0.0627 ms`)
| Rank | Parcel ID | Priority | Deadline (h) | Weight (kg) | Value | Dest | Item | Packing Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `P002` | P1 | 1.5 | 4 | 85 | `N6` | Cold-Chain Vaccine Kit | **SELECTED** |
| 2 | `P001` | P1 | 2.0 | 6 | 95 | `N2` | Server Rack Module | **SELECTED** |
| 3 | `P006` | P1 | 2.5 | 9 | 110 | `N7` | Avionics Spare Unit | Deferred |
| 4 | `P005` | P2 | 3.5 | 7 | 82 | `N4` | Lab Microscope Optics | Deferred |
| 5 | `P003` | P2 | 4.5 | 8 | 90 | `N3` | Marine Sensor Pack | Deferred |
| 6 | `P008` | P2 | 5.0 | 5 | 72 | `N6` | Surgical Sutures Box | **SELECTED** |
| 7 | `P010` | P3 | 6.5 | 2 | 38 | `N3` | Customs Manifest Folder | **SELECTED** |
| 8 | `P004` | P3 | 8.0 | 5 | 60 | `N5` | Artisan Bakery Crate | **SELECTED** |
| 9 | `P007` | P3 | 10.0 | 3 | 45 | `N1` | Retail POS Terminal | **SELECTED** |
| 10 | `P009` | P4 | 20.0 | 6 | 40 | `N4` | Textbook Archive | Deferred |

### 2.2 0/1 Knapsack Dynamic Programming Result (`0.0911 ms`)
- **Vehicle Capacity**: `25 kg`
- **Selected Parcels**: `P002`, `P001`, `P008`, `P010`, `P004`, `P007` (6 parcels)
- **Packed Weight**: `4 + 6 + 5 + 2 + 5 + 3 = 25 kg` (**100.0% utilization**)
- **Optimal Total Value**: `85 + 95 + 72 + 38 + 60 + 45 = 395`

Notice why DP outperforms a naive priority-greedy loader: taking `P006` (9 kg, value 110) alongside `P002` and `P001` would consume `19 kg` for value `290`, leaving only `6 kg` and capping total value below `395`. DP evaluates all valid subproblems and discovers the exact optimum of `395`.

![0/1 Knapsack DP Heatmap and Packing Breakdown](../outputs/charts/dp_heatmap_and_packing.png)

---

## Phase 3: Route Maker and Graph Processing Evidence

### 3.1 Required Stops & Dijkstra Shortest-Path Legs
The 6 selected parcels require visiting **5 unique customer stops**: `{N1, N2, N3, N5, N6}` (zones `N4` and `N7` have no packed parcels and are skipped as delivery stops, though `N4` serves as a transit road junction!).

- **Dijkstra APSP Runtime**: `0.3683 ms`
- **Nearest-Neighbor TSP Runtime**: `0.0354 ms`

| Leg | Stop Transition | Distance (km) | Shortest Road Path (Dijkstra) |
| :---: | :--- | :---: | :--- |
| 1 | `D0 -> N1` | 4.20 | `D0 -> N1` |
| 2 | `N1 -> N6` | 4.50 | `N1 -> N6` |
| 3 | `N6 -> N5` | 5.30 | `N6 -> N5` |
| 4 | `N5 -> N3` | 11.10 | `N5 -> N4 -> N3` (multi-hop via `N4`) |
| 5 | `N3 -> N2` | 5.60 | `N3 -> N2` |
| 6 | `N2 -> D0` | 9.00 | `N2 -> N1 -> D0` (multi-hop via `N1`) |

- **Final Nearest-Neighbor Stop Sequence**: `D0 -> N1 -> N6 -> N5 -> N3 -> N2 -> D0`
- **Expanded Road-by-Road Path**: `D0 -> N1 -> N6 -> N5 -> N4 -> N3 -> N2 -> N1 -> D0`
- **Total Route Length (Nearest-Neighbor TSP)**: **39.70 km**
- **2-Opt Refined Stop Sequence**: `D0 -> N1 -> N2 -> N3 -> N5 -> N6 -> D0` (**37.40 km**, saving `2.30 km` in `+0.1035 ms`)

![Delivery Route Map](../outputs/charts/delivery_route_map.png)

---

## Phase 4: Performance Testing and Optimization

### 4.1 Pipeline Scaling Benchmarks (Averaged over 3 Trials)
| Scale | Parcels | Nodes | Cap (kg) | Packed | Stops | Merge Sort (ms) | Knapsack DP (ms) | Dijkstra (ms) | NN TSP (ms) | 2-Opt (ms) | Total (ms) | NN Dist (km) | 2-Opt Dist (km) | Dist Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XS` | 10 | 8 | 25 | 4 | 3 | 0.0326 | 0.0522 | 0.0603 | 0.0126 | 0.0160 | 0.2074 | 99.55 | 99.55 | 0.00% |
| `S` | 25 | 15 | 60 | 16 | 12 | 0.0795 | 0.2421 | 0.5118 | 0.0494 | 0.5370 | 1.4820 | 441.45 | 395.52 | 10.40% |
| `M` | 50 | 25 | 100 | 22 | 15 | 0.1492 | 0.6601 | 0.7369 | 0.0539 | 1.4351 | 3.1029 | 465.97 | 430.85 | 7.54% |
| `L` | 100 | 50 | 180 | 44 | 33 | 0.3721 | 2.2437 | 4.0436 | 0.1911 | 20.1571 | 27.1287 | 633.88 | 600.27 | 5.30% |
| `XL` | 200 | 80 | 300 | 79 | 52 | 0.7992 | 7.5068 | 10.2583 | 0.4283 | 212.0828 | 231.2660 | 932.44 | 740.61 | **20.57%** |
| `XXL` | 400 | 120 | 500 | 132 | 73 | 1.8849 | 28.7263 | 29.7233 | 1.0437 | 367.4975 | 429.1622 | 1034.00 | 879.86 | **14.91%** |

### 4.2 Sorting Algorithm Benchmark Comparison
| Parcels ($n$) | Merge Sort (ms) | Merge Comps | Quick Sort (ms) | Quick Comps | Insertion Sort (ms) | Insertion Comps |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | 0.1628 | 220 | 0.1249 | 324 | 0.1998 | 694 |
| 150 | 0.5380 | 883 | 0.4364 | 1,209 | 1.4539 | 5,827 |
| 400 | 1.6006 | 2,958 | 1.3912 | 3,787 | 10.2257 | 39,727 |
| 800 | 3.7497 | 6,727 | 2.9329 | 8,495 | 52.5819 | 160,380 |
| 1,500 | **7.4548** | **13,961** | **5.8439** | 17,703 | **153.5361** | 567,575 |

![Runtime Comparison Charts](../outputs/charts/runtime_comparison.png)
![TSP Optimization Comparison](../outputs/charts/tsp_optimization_comparison.png)

### 4.3 Analysis & Future Optimization Opportunities
1. **$O(1)$ Delta Evaluation in 2-Opt**: Currently `two_opt_tsp` calls `calculate_route_distance` over the whole array per swap test ($O(k)$ inside an $O(k^2)$ loop, giving $O(k^3)$ per pass and `367.5 ms` at `k=73`). Replacing full-tour summation with constant-time edge delta `(d(a,c)+d(b,d)) - (d(a,b)+d(c,d))` reduces each pass to $O(k^2)$, cutting XXL 2-Opt runtime by >10x.
2. **1D Space-Optimized Knapsack for Large Capacities**: When the DP table visualization is not required, rolling 1D DP reduces memory from $O(n \cdot W)$ to $O(W)$ (or meet-in-the-middle / branch-and-bound when $W$ is very large or fractional weights are introduced).
3. **A\* Heuristic for Road Shortest Paths**: Using Euclidean `(x, y)` coordinates as an admissible heuristic $h(v)$ in A\* can accelerate single-pair queries on dense metropolitan maps compared to plain Dijkstra.
4. **Multi-Vehicle / Time-Window Extensions (VRPTW)**: Deferred parcels from one trip can be automatically scheduled onto a second courier van or sequential wave while enforcing explicit arrival-time constraints against `deadline_hours`.

---

## Phase 5: Final Verification & Execution Evidence

### 5.1 Correctness Verification
All 7 unit and integration tests in `tests/test_courier_system.py` passed (`Ran 7 tests in 0.004s, OK`), verifying:
- Identical canonical ordering across Merge Sort, Quick Sort, and Insertion Sort.
- Exact 0/1 Knapsack DP optimality against exhaustive brute-force subsets, plus zero-capacity and overweight edge cases.
- Dijkstra multi-hop optimality over misleading direct edges and disconnected-node error handling.
- End-to-end tour completeness (`D0` start/end and full coverage of every packed parcel destination).

### 5.2 CLI Execution Trace Screenshot
![CLI Execution Trace Screenshot](../outputs/screenshots/cli_execution_trace.png)
