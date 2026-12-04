"""Unit and integration tests for the Intelligent Courier Planning System."""

from __future__ import annotations

import itertools
import unittest
from pathlib import Path

from src.data_loader import load_dataset
from src.graph_routing import (
    CityGraph,
    calculate_route_distance,
    compute_stop_shortest_paths,
    dijkstra,
    nearest_neighbor_tsp,
    reconstruct_path,
    two_opt_tsp,
)
from src.knapsack import solve_knapsack_dp
from src.models import DeliveryPoint, Parcel
from src.planner import CourierPlanner
from src.sorting import sort_parcels

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestSorting(unittest.TestCase):
    def setUp(self) -> None:
        self.parcels = [
            Parcel("P3", "N2", 5, 40, priority=3, deadline_hours=8.0),
            Parcel("P1", "N1", 4, 80, priority=1, deadline_hours=2.0),
            Parcel("P2", "N3", 3, 60, priority=1, deadline_hours=2.0),
            Parcel("P4", "N4", 6, 70, priority=2, deadline_hours=4.0),
        ]

    def test_all_algorithms_produce_identical_order(self) -> None:
        expected_ids = ["P1", "P2", "P4", "P3"]
        for algo in ("merge_sort", "quick_sort", "insertion_sort"):
            res = sort_parcels(self.parcels, algorithm=algo)
            self.assertEqual([p.parcel_id for p in res.sorted_parcels], expected_ids)
            self.assertGreater(res.comparisons, 0)


class TestKnapsackDP(unittest.TestCase):
    def test_matches_bruteforce_optimal_value(self) -> None:
        parcels = [
            Parcel("A", "N1", weight=3, value=25, priority=1, deadline_hours=2.0),
            Parcel("B", "N2", weight=4, value=35, priority=2, deadline_hours=3.0),
            Parcel("C", "N3", weight=5, value=48, priority=1, deadline_hours=4.0),
            Parcel("D", "N4", weight=2, value=19, priority=3, deadline_hours=5.0),
            Parcel("E", "N5", weight=6, value=55, priority=2, deadline_hours=6.0),
        ]
        capacity = 9
        res = solve_knapsack_dp(parcels, capacity=capacity)

        best_val = 0
        for r in range(len(parcels) + 1):
            for subset in itertools.combinations(parcels, r):
                if sum(p.weight for p in subset) <= capacity:
                    best_val = max(best_val, sum(p.value for p in subset))

        self.assertEqual(res.total_value, best_val)
        self.assertLessEqual(res.total_weight, capacity)
        self.assertEqual(sum(p.value for p in res.selected_parcels), res.total_value)
        self.assertEqual(
            len(res.selected_parcels) + len(res.excluded_parcels),
            len(parcels),
        )

    def test_zero_capacity_and_overweight(self) -> None:
        parcels = [Parcel("P1", "N1", weight=10, value=50, priority=1, deadline_hours=1.0)]
        zero_res = solve_knapsack_dp(parcels, capacity=0)
        self.assertEqual(zero_res.selected_parcels, [])
        self.assertEqual(zero_res.total_value, 0)

        small_res = solve_knapsack_dp(parcels, capacity=5)
        self.assertEqual(small_res.selected_parcels, [])
        self.assertEqual(small_res.total_weight, 0)


class TestGraphAndRouting(unittest.TestCase):
    def _build_sample_graph(self) -> CityGraph:
        g = CityGraph()
        g.add_node(DeliveryPoint("D0", "Depot", 0, 0, is_depot=True))
        g.add_node(DeliveryPoint("A", "Stop A", 1, 0))
        g.add_node(DeliveryPoint("B", "Stop B", 2, 0))
        g.add_node(DeliveryPoint("C", "Stop C", 3, 0))
        # Direct D0->B is 10, but D0->A->B is 3 + 2 = 5!
        g.add_edge("D0", "A", 3.0)
        g.add_edge("A", "B", 2.0)
        g.add_edge("D0", "B", 10.0)
        g.add_edge("B", "C", 4.0)
        g.add_edge("A", "C", 8.0)
        return g

    def test_dijkstra_finds_shorter_multihop_path(self) -> None:
        g = self._build_sample_graph()
        dists, prev = dijkstra(g, "D0")
        self.assertAlmostEqual(dists["B"], 5.0)
        self.assertEqual(reconstruct_path(prev, "D0", "B"), ["D0", "A", "B"])
        self.assertAlmostEqual(dists["C"], 9.0)
        self.assertEqual(reconstruct_path(prev, "D0", "C"), ["D0", "A", "B", "C"])

    def test_tsp_visits_all_required_stops_and_returns_to_depot(self) -> None:
        g = self._build_sample_graph()
        stops = ["D0", "A", "B", "C"]
        pw_dists, _ = compute_stop_shortest_paths(g, stops)
        tour = nearest_neighbor_tsp("D0", ["A", "B", "C"], pw_dists)
        self.assertEqual(tour[0], "D0")
        self.assertEqual(tour[-1], "D0")
        self.assertEqual(set(tour), {"D0", "A", "B", "C"})

        opt_tour = two_opt_tsp(tour, pw_dists)
        self.assertLessEqual(
            calculate_route_distance(opt_tour, pw_dists),
            calculate_route_distance(tour, pw_dists) + 1e-9,
        )

    def test_disconnected_stop_raises(self) -> None:
        g = CityGraph()
        g.add_node(DeliveryPoint("D0", "Depot", 0, 0, is_depot=True))
        g.add_node(DeliveryPoint("ISLAND", "Isolated", 10, 10))
        pw_dists, _ = compute_stop_shortest_paths(g, ["D0", "ISLAND"])
        with self.assertRaises(ValueError):
            nearest_neighbor_tsp("D0", ["ISLAND"], pw_dists)


class TestEndToEndIntegration(unittest.TestCase):
    def test_small_courier_dataset_pipeline(self) -> None:
        dataset_path = PROJECT_ROOT / "datasets" / "small_courier.json"
        name, cap, depot, parcels, graph = load_dataset(dataset_path)
        planner = CourierPlanner(sort_algorithm="merge_sort", enable_two_opt=True)
        plan = planner.plan(name, parcels, graph, depot, cap)

        self.assertLessEqual(plan.packing_result.total_weight, cap)
        self.assertGreater(plan.packing_result.total_value, 0)
        self.assertEqual(plan.route_result.stop_sequence[0], depot)
        self.assertEqual(plan.route_result.stop_sequence[-1], depot)
        for p in plan.packing_result.selected_parcels:
            self.assertIn(p.destination, plan.route_result.stop_sequence)

    def test_web_payload_builder(self) -> None:
        from web_app import build_plan_payload

        payload = build_plan_payload("small_courier.json", None, "merge_sort", True)
        self.assertEqual(payload["dataset_name"], "small_courier")
        self.assertEqual(payload["packing"]["total_value"], 395)
        self.assertEqual(payload["route"]["stop_sequence"][0], "D0")
        self.assertEqual(payload["route"]["stop_sequence"][-1], "D0")


if __name__ == "__main__":
    unittest.main()
