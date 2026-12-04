"""Graph representation, Dijkstra's shortest paths, and TSP route planning."""

from __future__ import annotations

import heapq
import math
import time
from typing import Dict, List, Optional, Tuple

from src.models import DeliveryPoint, RouteResult, ShortestPathLeg


class CityGraph:
    """Weighted graph modeling delivery points and road distances."""

    def __init__(self) -> None:
        self.nodes: Dict[str, DeliveryPoint] = {}
        self.adjacency: Dict[str, List[Tuple[str, float]]] = {}

    def add_node(self, point: DeliveryPoint) -> None:
        """Register a delivery point or depot node."""
        self.nodes[point.node_id] = point
        self.adjacency.setdefault(point.node_id, [])

    def add_edge(
        self,
        source: str,
        target: str,
        distance: float,
        bidirectional: bool = True,
    ) -> None:
        """Add a weighted road edge between two existing nodes."""
        if source not in self.nodes:
            raise ValueError(f"Unknown source node '{source}'")
        if target not in self.nodes:
            raise ValueError(f"Unknown target node '{target}'")
        if distance < 0:
            raise ValueError(f"Edge distance cannot be negative: {distance}")

        self.adjacency[source].append((target, float(distance)))
        if bidirectional and source != target:
            self.adjacency[target].append((source, float(distance)))

    def unique_edges(self) -> List[Tuple[str, str, float]]:
        """Return deduplicated undirected edges for reporting and plotting."""
        seen = set()
        edges: List[Tuple[str, str, float]] = []
        for u, nbrs in self.adjacency.items():
            for v, dist in nbrs:
                key = tuple(sorted((u, v)))
                if key not in seen:
                    seen.add(key)
                    edges.append((u, v, dist))
        return edges


def dijkstra(
    graph: CityGraph,
    start: str,
) -> Tuple[Dict[str, float], Dict[str, Optional[str]]]:
    """Compute shortest-path distances and predecessor map from `start` via min-heap."""
    if start not in graph.nodes:
        raise ValueError(f"Start node '{start}' does not exist in the graph")

    distances: Dict[str, float] = {nid: math.inf for nid in graph.nodes}
    previous: Dict[str, Optional[str]] = {nid: None for nid in graph.nodes}
    distances[start] = 0.0

    heap: List[Tuple[float, str]] = [(0.0, start)]
    while heap:
        curr_dist, u = heapq.heappop(heap)
        if curr_dist > distances[u]:
            continue
        for v, weight in graph.adjacency[u]:
            cand = curr_dist + weight
            if cand < distances[v]:
                distances[v] = cand
                previous[v] = u
                heapq.heappush(heap, (cand, v))

    return distances, previous


def reconstruct_path(
    previous: Dict[str, Optional[str]],
    start: str,
    target: str,
) -> List[str]:
    """Reconstruct node path from `start` to `target` using Dijkstra's predecessor map."""
    if start == target:
        return [start]
    if previous.get(target) is None:
        return []

    path: List[str] = []
    curr: Optional[str] = target
    while curr is not None:
        path.append(curr)
        if curr == start:
            break
        curr = previous.get(curr)

    path.reverse()
    if not path or path[0] != start:
        return []
    return path


def compute_stop_shortest_paths(
    graph: CityGraph,
    stops: List[str],
) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], List[str]]]:
    """Run Dijkstra from each required stop to build pairwise shortest distances and paths."""
    pairwise_distances: Dict[Tuple[str, str], float] = {}
    pairwise_paths: Dict[Tuple[str, str], List[str]] = {}

    unique_stops = list(dict.fromkeys(stops))
    for src in unique_stops:
        dists, prev = dijkstra(graph, src)
        for dst in unique_stops:
            pairwise_distances[(src, dst)] = dists[dst]
            pairwise_paths[(src, dst)] = reconstruct_path(prev, src, dst)

    return pairwise_distances, pairwise_paths


def nearest_neighbor_tsp(
    depot_id: str,
    required_stops: List[str],
    pairwise_distances: Dict[Tuple[str, str], float],
) -> List[str]:
    """Build a closed delivery tour starting and ending at `depot_id` via Nearest-Neighbor."""
    unvisited = sorted(set(s for s in required_stops if s != depot_id))
    if not unvisited:
        return [depot_id]

    route = [depot_id]
    current = depot_id
    remaining = set(unvisited)

    while remaining:
        # Sort candidates by distance first, then stop ID for deterministic tie-breaking.
        next_stop = min(
            remaining,
            key=lambda cand: (pairwise_distances.get((current, cand), math.inf), cand),
        )
        dist = pairwise_distances.get((current, next_stop), math.inf)
        if math.isinf(dist):
            raise ValueError(f"Delivery point '{next_stop}' is unreachable from '{current}'")
        route.append(next_stop)
        remaining.remove(next_stop)
        current = next_stop

    return_dist = pairwise_distances.get((current, depot_id), math.inf)
    if math.isinf(return_dist):
        raise ValueError(f"Depot '{depot_id}' is unreachable from '{current}'")
    route.append(depot_id)
    return route


def calculate_route_distance(
    stop_sequence: List[str],
    pairwise_distances: Dict[Tuple[str, str], float],
) -> float:
    """Sum shortest-path leg distances along a stop sequence."""
    if len(stop_sequence) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(stop_sequence, stop_sequence[1:]):
        total += pairwise_distances[(a, b)]
    return round(total, 4)


def two_opt_tsp(
    stop_sequence: List[str],
    pairwise_distances: Dict[Tuple[str, str], float],
) -> List[str]:
    """Apply 2-Opt local search to improve an existing closed TSP tour."""
    if len(stop_sequence) <= 4:
        return stop_sequence[:]

    best = stop_sequence[:]
    best_dist = calculate_route_distance(best, pairwise_distances)
    improved = True

    while improved:
        improved = False
        # Keep index 0 and last index fixed at the depot.
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                candidate = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                cand_dist = calculate_route_distance(candidate, pairwise_distances)
                if cand_dist + 1e-9 < best_dist:
                    best = candidate
                    best_dist = cand_dist
                    improved = True
                    break
            if improved:
                break

    return best


def plan_delivery_route(
    graph: CityGraph,
    depot_id: str,
    destinations: List[str],
    enable_two_opt: bool = True,
) -> RouteResult:
    """Plan the complete delivery route using Dijkstra + Nearest-Neighbor TSP (+ optional 2-Opt)."""
    if depot_id not in graph.nodes:
        raise ValueError(f"Depot '{depot_id}' not found in graph")

    unique_destinations = sorted(set(d for d in destinations if d != depot_id))
    stops_to_process = [depot_id] + unique_destinations

    t0 = time.perf_counter()
    pairwise_distances, pairwise_paths = compute_stop_shortest_paths(graph, stops_to_process)
    dijkstra_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    stop_sequence = nearest_neighbor_tsp(depot_id, unique_destinations, pairwise_distances)
    tsp_ms = (time.perf_counter() - t1) * 1000.0

    legs: List[ShortestPathLeg] = []
    expanded_road_path: List[str] = []
    for a, b in zip(stop_sequence, stop_sequence[1:]):
        road_path = pairwise_paths[(a, b)]
        leg_dist = round(pairwise_distances[(a, b)], 4)
        legs.append(ShortestPathLeg(from_stop=a, to_stop=b, distance=leg_dist, road_path=road_path))
        if not expanded_road_path:
            expanded_road_path.extend(road_path)
        else:
            expanded_road_path.extend(road_path[1:])

    if not expanded_road_path and stop_sequence:
        expanded_road_path = [depot_id]

    total_distance = calculate_route_distance(stop_sequence, pairwise_distances)

    optimized_seq: Optional[List[str]] = None
    optimized_dist: Optional[float] = None
    two_opt_ms: Optional[float] = None
    if enable_two_opt:
        t2 = time.perf_counter()
        optimized_seq = two_opt_tsp(stop_sequence, pairwise_distances)
        optimized_dist = calculate_route_distance(optimized_seq, pairwise_distances)
        two_opt_ms = (time.perf_counter() - t2) * 1000.0

    return RouteResult(
        depot_id=depot_id,
        required_stops=unique_destinations,
        stop_sequence=stop_sequence,
        legs=legs,
        expanded_road_path=expanded_road_path,
        total_distance=total_distance,
        dijkstra_runtime_ms=dijkstra_ms,
        tsp_runtime_ms=tsp_ms,
        pairwise_distances=pairwise_distances,
        pairwise_paths=pairwise_paths,
        optimized_stop_sequence=optimized_seq,
        optimized_distance=optimized_dist,
        two_opt_runtime_ms=two_opt_ms,
    )
