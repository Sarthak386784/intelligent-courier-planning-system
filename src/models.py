"""Domain models for the Intelligent Courier Planning System."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Parcel:
    """Represents a single courier parcel with weight, value, deadline, and priority."""

    parcel_id: str
    destination: str
    weight: int
    value: int
    priority: int  # 1 = Highest (Critical), 2 = High, 3 = Medium, 4 = Standard
    deadline_hours: float
    description: str = ""

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"Parcel {self.parcel_id}: weight must be positive, got {self.weight}")
        if self.value < 0:
            raise ValueError(f"Parcel {self.parcel_id}: value cannot be negative, got {self.value}")
        if self.priority < 1:
            raise ValueError(f"Parcel {self.parcel_id}: priority must be >= 1, got {self.priority}")
        if self.deadline_hours <= 0:
            raise ValueError(
                f"Parcel {self.parcel_id}: deadline_hours must be positive, got {self.deadline_hours}"
            )

    @property
    def value_density(self) -> float:
        """Value per unit weight."""
        return self.value / self.weight


@dataclass(frozen=True)
class DeliveryPoint:
    """Represents a depot or customer delivery location on the city map."""

    node_id: str
    name: str
    x: float
    y: float
    is_depot: bool = False


@dataclass(frozen=True)
class Edge:
    """Represents a road segment connecting two delivery points."""

    source: str
    target: str
    distance: float


@dataclass
class SortingResult:
    """Result and telemetry from sorting parcels."""

    algorithm: str
    sorted_parcels: List[Parcel]
    comparisons: int
    runtime_ms: float


@dataclass
class PackingResult:
    """Result and DP evidence from the 0/1 Knapsack parcel packing step."""

    capacity: int
    selected_parcels: List[Parcel]
    excluded_parcels: List[Parcel]
    total_weight: int
    total_value: int
    utilization_pct: float
    dp_table: List[List[int]]
    runtime_ms: float


@dataclass
class ShortestPathLeg:
    """Represents one shortest-path transition between two consecutive route stops."""

    from_stop: str
    to_stop: str
    distance: float
    road_path: List[str]


@dataclass
class RouteResult:
    """Result from Dijkstra APSP + Nearest-Neighbor TSP route construction."""

    depot_id: str
    required_stops: List[str]
    stop_sequence: List[str]
    legs: List[ShortestPathLeg]
    expanded_road_path: List[str]
    total_distance: float
    dijkstra_runtime_ms: float
    tsp_runtime_ms: float
    pairwise_distances: Dict[Tuple[str, str], float] = field(default_factory=dict)
    pairwise_paths: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)
    optimized_stop_sequence: Optional[List[str]] = None
    optimized_distance: Optional[float] = None
    two_opt_runtime_ms: Optional[float] = None


@dataclass
class CourierPlan:
    """Complete end-to-end execution output of the Intelligent Courier Planner."""

    dataset_name: str
    sorting_result: SortingResult
    packing_result: PackingResult
    route_result: RouteResult
    total_runtime_ms: float
