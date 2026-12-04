"""End-to-end Intelligent Courier Planning orchestrator."""

from __future__ import annotations

import time
from typing import List

from src.graph_routing import CityGraph, plan_delivery_route
from src.knapsack import solve_knapsack_dp
from src.models import CourierPlan, Parcel
from src.sorting import sort_parcels


class CourierPlanner:
    """Integrates parcel prioritization, 0/1 Knapsack packing, Dijkstra APSP, and TSP routing."""

    def __init__(
        self,
        sort_algorithm: str = "merge_sort",
        sort_mode: str = "priority_deadline",
        enable_two_opt: bool = True,
    ) -> None:
        self.sort_algorithm = sort_algorithm
        self.sort_mode = sort_mode
        self.enable_two_opt = enable_two_opt

    def plan(
        self,
        dataset_name: str,
        parcels: List[Parcel],
        graph: CityGraph,
        depot_id: str,
        vehicle_capacity: int,
    ) -> CourierPlan:
        """Run the full 3-stage algorithmic pipeline and return detailed telemetry."""
        t_start = time.perf_counter()

        # Phase 2A: Prioritize parcels by priority & deadline.
        sorting_result = sort_parcels(
            parcels,
            algorithm=self.sort_algorithm,
            mode=self.sort_mode,
        )

        # Phase 2B: Optimize box/vehicle loading with 0/1 Knapsack DP.
        packing_result = solve_knapsack_dp(
            sorting_result.sorted_parcels,
            capacity=vehicle_capacity,
        )

        # Phase 3: Compute shortest paths (Dijkstra) & delivery route (Nearest-Neighbor TSP).
        destinations = [p.destination for p in packing_result.selected_parcels]
        route_result = plan_delivery_route(
            graph=graph,
            depot_id=depot_id,
            destinations=destinations,
            enable_two_opt=self.enable_two_opt,
        )

        total_runtime_ms = (time.perf_counter() - t_start) * 1000.0
        return CourierPlan(
            dataset_name=dataset_name,
            sorting_result=sorting_result,
            packing_result=packing_result,
            route_result=route_result,
            total_runtime_ms=total_runtime_ms,
        )
