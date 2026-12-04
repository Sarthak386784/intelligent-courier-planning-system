"""Dataset loading, saving, and deterministic synthetic dataset generation."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from src.graph_routing import CityGraph
from src.models import DeliveryPoint, Edge, Parcel


def load_dataset(path: str | Path) -> Tuple[str, int, str, List[Parcel], CityGraph]:
    """Load a courier planning dataset from JSON.

    Returns:
        Tuple of (dataset_name, vehicle_capacity, depot_id, parcels, city_graph).
    """
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    dataset_name = raw.get("dataset_name", file_path.stem)
    vehicle_capacity = int(raw["vehicle_capacity"])
    depot_id = str(raw["depot_id"])

    parcels = [
        Parcel(
            parcel_id=str(p["parcel_id"]),
            destination=str(p["destination"]),
            weight=int(p["weight"]),
            value=int(p["value"]),
            priority=int(p["priority"]),
            deadline_hours=float(p["deadline_hours"]),
            description=str(p.get("description", "")),
        )
        for p in raw["parcels"]
    ]

    graph = CityGraph()
    for n in raw["nodes"]:
        point = DeliveryPoint(
            node_id=str(n["node_id"]),
            name=str(n["name"]),
            x=float(n["x"]),
            y=float(n["y"]),
            is_depot=bool(n.get("is_depot", n["node_id"] == depot_id)),
        )
        graph.add_node(point)

    for e in raw["edges"]:
        graph.add_edge(
            source=str(e["source"]),
            target=str(e["target"]),
            distance=float(e["distance"]),
            bidirectional=bool(e.get("bidirectional", True)),
        )

    return dataset_name, vehicle_capacity, depot_id, parcels, graph


def save_dataset(
    path: str | Path,
    dataset_name: str,
    vehicle_capacity: int,
    depot_id: str,
    parcels: List[Parcel],
    graph: CityGraph,
) -> None:
    """Serialize a courier dataset to JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    seen_edges = set()
    edges_payload = []
    for src, neighbors in graph.adjacency.items():
        for dst, dist in neighbors:
            pair = tuple(sorted((src, dst)))
            if pair in seen_edges:
                continue
            seen_edges.add(pair)
            edges_payload.append({"source": src, "target": dst, "distance": dist, "bidirectional": True})

    payload = {
        "dataset_name": dataset_name,
        "vehicle_capacity": vehicle_capacity,
        "depot_id": depot_id,
        "nodes": [
            {
                "node_id": node.node_id,
                "name": node.name,
                "x": node.x,
                "y": node.y,
                "is_depot": node.is_depot,
            }
            for node in graph.nodes.values()
        ],
        "edges": edges_payload,
        "parcels": [
            {
                "parcel_id": p.parcel_id,
                "destination": p.destination,
                "weight": p.weight,
                "value": p.value,
                "priority": p.priority,
                "deadline_hours": p.deadline_hours,
                "description": p.description,
            }
            for p in parcels
        ],
    }

    with file_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def generate_synthetic_dataset(
    dataset_name: str,
    num_nodes: int,
    num_parcels: int,
    vehicle_capacity: int,
    seed: int = 42,
    max_parcel_weight: int = 15,
) -> Tuple[str, int, str, List[Parcel], CityGraph]:
    """Generate a connected planar-like city graph and realistic courier parcels."""
    if num_nodes < 3:
        raise ValueError("num_nodes must be at least 3")
    if num_parcels < 1:
        raise ValueError("num_parcels must be at least 1")

    rng = random.Random(seed)
    depot_id = "D0"
    graph = CityGraph()

    # Place depot near center and customer zones across a 100x100 grid.
    graph.add_node(DeliveryPoint(node_id=depot_id, name="Central Hub", x=50.0, y=50.0, is_depot=True))
    customer_ids: List[str] = []
    for i in range(1, num_nodes):
        nid = f"N{i}"
        customer_ids.append(nid)
        x = round(rng.uniform(5.0, 95.0), 2)
        y = round(rng.uniform(5.0, 95.0), 2)
        graph.add_node(DeliveryPoint(node_id=nid, name=f"Zone-{i:02d}", x=x, y=y, is_depot=False))

    all_ids = [depot_id] + customer_ids

    def euclid(a: str, b: str) -> float:
        na, nb = graph.nodes[a], graph.nodes[b]
        return math.hypot(na.x - nb.x, na.y - nb.y)

    # First build a random spanning tree so the graph is guaranteed connected.
    shuffled = all_ids[:]
    rng.shuffle(shuffled)
    for idx in range(1, len(shuffled)):
        u = shuffled[idx]
        # Connect to one of the nearest already-connected nodes for realistic road geometry.
        candidates = shuffled[:idx]
        candidates.sort(key=lambda v: euclid(u, v))
        v = candidates[0] if len(candidates) == 1 else rng.choice(candidates[: min(3, len(candidates))])
        road_factor = rng.uniform(1.05, 1.30)
        dist = round(max(1.0, euclid(u, v) * road_factor), 2)
        graph.add_edge(u, v, dist, bidirectional=True)

    # Add extra local road connections (k-nearest neighbors) to create alternative routes.
    existing_pairs: Dict[Tuple[str, str], bool] = {}
    for u, nbrs in graph.adjacency.items():
        for v, _ in nbrs:
            existing_pairs[tuple(sorted((u, v)))] = True

    for u in all_ids:
        nearest = sorted((v for v in all_ids if v != u), key=lambda v: euclid(u, v))[:4]
        for v in nearest:
            pair = tuple(sorted((u, v)))
            if pair not in existing_pairs and rng.random() < 0.65:
                dist = round(max(1.0, euclid(u, v) * rng.uniform(1.05, 1.35)), 2)
                graph.add_edge(u, v, dist, bidirectional=True)
                existing_pairs[pair] = True

    categories = [
        "Medical Kit",
        "Electronics",
        "Legal Docs",
        "Auto Parts",
        "Lab Sample",
        "Retail Order",
        "Fresh Produce",
        "Office Supply",
    ]
    parcels: List[Parcel] = []
    for i in range(1, num_parcels + 1):
        priority = rng.choices([1, 2, 3, 4], weights=[0.2, 0.3, 0.3, 0.2])[0]
        deadline_map = {
            1: round(rng.uniform(1.5, 4.0), 1),
            2: round(rng.uniform(4.0, 8.0), 1),
            3: round(rng.uniform(8.0, 16.0), 1),
            4: round(rng.uniform(16.0, 36.0), 1),
        }
        weight = rng.randint(1, max_parcel_weight)
        # Higher priority parcels tend to carry higher dispatch value.
        priority_bonus = (5 - priority) * 18
        value = weight * rng.randint(8, 16) + priority_bonus + rng.randint(5, 25)
        dest = rng.choice(customer_ids)
        parcels.append(
            Parcel(
                parcel_id=f"P{i:03d}",
                destination=dest,
                weight=weight,
                value=value,
                priority=priority,
                deadline_hours=deadline_map[priority],
                description=rng.choice(categories),
            )
        )

    return dataset_name, vehicle_capacity, depot_id, parcels, graph
