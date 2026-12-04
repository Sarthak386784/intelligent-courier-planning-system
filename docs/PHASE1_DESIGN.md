# Phase 1: Courier Problem Design and Planning

## 1. Problem Statement
An intelligent courier planning system must take a manifest of pending parcels, a vehicle weight capacity $W$, a road network of customer delivery zones connected to a central depot $D_0$, and produce:
1. A **prioritized parcel dispatch queue** ordered by urgency and delivery deadlines.
2. An **optimal packing plan** maximizing packed dispatch value without exceeding vehicle weight capacity $W$.
3. An **ordered, distance-minimized delivery route** starting at $D_0$, visiting every delivery stop required by the packed parcels via shortest road paths, and returning to $D_0$.

---

## 2. Data Model Design

### 2.1 Parcel Attributes (`src/models.py` -> `Parcel`)
| Attribute | Type | Description |
| :--- | :--- | :--- |
| `parcel_id` | `str` | Unique parcel identifier (e.g., `P001`) |
| `destination` | `str` | Target delivery node ID (e.g., `N2`) |
| `weight` | `int` | Positive integer weight in kg (used as DP capacity dimension) |
| `value` | `int` | Dispatch utility / priority-weighted value |
| `priority` | `int` | Urgency tier (`1` = Critical, `2` = High, `3` = Medium, `4` = Standard) |
| `deadline_hours` | `float` | Delivery SLA window in hours |
| `description` | `str` | Human-readable cargo label |

### 2.2 Delivery Points & City Graph (`DeliveryPoint`, `CityGraph`)
- **Nodes (`DeliveryPoint`)**: `node_id`, `name`, spatial `(x, y)` coordinates (km), and `is_depot` flag.
- **Edges (`Edge`)**: Bidirectional weighted road segments `(source, target, distance)` stored in an **adjacency list** (`Dict[str, List[Tuple[str, float]]]`) for $O(V + E)$ memory efficiency on sparse city road networks.

### 2.3 JSON Dataset Format (`datasets/*.json`)
```json
{
  "dataset_name": "small_courier",
  "vehicle_capacity": 25,
  "depot_id": "D0",
  "nodes": [ { "node_id": "D0", "name": "Central Depot", "x": 50.0, "y": 50.0, "is_depot": true } ],
  "edges": [ { "source": "D0", "target": "N1", "distance": 4.2, "bidirectional": true } ],
  "parcels": [ { "parcel_id": "P001", "destination": "N2", "weight": 6, "value": 95, "priority": 1, "deadline_hours": 2.0 } ]
}
```

---

## 3. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["Input JSON Dataset<br/>(Parcels, City Graph, Capacity W)"] --> B["Phase 2A: Merge Sort<br/>Prioritize by (Priority, Deadline, -Value)"]
    B --> C["Phase 2B: 0/1 Knapsack DP<br/>Maximize Value s.t. Weight <= W"]
    C --> D["Extract Unique<br/>Required Stops S"]
    D --> E["Phase 3A: Dijkstra's Algorithm<br/>Shortest Paths Between {D0} U S"]
    E --> F["Phase 3B: Nearest-Neighbor TSP<br/>(Optional 2-Opt Refinement)"]
    F --> G["Final Courier Plan<br/>(Packing List, Route Tour, Trace, Charts)"]
```

---

## 4. Algorithm Selection & Complexity Rationale

| Stage | Selected Algorithm | Time Complexity | Space Complexity | Why Suitable |
| :--- | :--- | :--- | :--- | :--- |
| **Parcel Prioritization** | **Merge Sort** (compared vs. Quick Sort & Insertion Sort) | $O(n \log n)$ worst-case | $O(n)$ | **Stable** multi-key sorting (`priority`, `deadline_hours`, `-value`) with guaranteed $O(n \log n)$ worst-case runtime, avoiding Quick Sort's $O(n^2)$ adversarial risk and Insertion Sort's $O(n^2)$ scaling. |
| **Box Filling** | **0/1 Knapsack Dynamic Programming** | $O(n \cdot W)$ | $O(n \cdot W)$ | Parcels are indivisible (`0/1` choice). Greedy selection by value-density can be suboptimal; DP guarantees exact global maximum value under integer capacity $W$ and enables full DP table verification. |
| **Shortest Paths** | **Dijkstra's Algorithm** (binary min-heap) | $O(k \cdot (V + E) \log V)$ for $k = \|S\| + 1$ stops | $O(V + E + k^2)$ | Road distances are non-negative. Road networks are non-complete graphs, so direct edges may not exist or may be slower than multi-hop routes. Running Dijkstra from each required stop yields exact pairwise distances and road paths. |
| **Route Ordering** | **Nearest-Neighbor TSP** (+ **2-Opt** comparison) | $O(k^2)$ NN, $O(k^3)$ 2-Opt | $O(k^2)$ | Exact TSP is NP-hard ($O(k!)$ / $O(k^2 2^k)$). Nearest-Neighbor constructs a valid closed tour in sub-millisecond time, and 2-Opt optionally removes crossing legs for significant distance reduction. |
