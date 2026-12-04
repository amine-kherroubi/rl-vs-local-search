"""Deterministic OR-Tools reference tours and a coordinate-keyed CSV cache."""

import csv
import hashlib
from pathlib import Path

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from tsp_rl.instances import distance_matrix, tour_length


def coordinate_key(coordinates: np.ndarray) -> str:
    """Hash exact float coordinates so cache rows cannot cross instances."""
    array = np.ascontiguousarray(coordinates, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def solve_reference(
    coordinates: np.ndarray, solution_limit: int
) -> tuple[float, list[int]]:
    """Solve a routing model with a fixed solution limit and float tour length."""
    if solution_limit < 1:
        raise ValueError("solution_limit must be positive")
    distances = distance_matrix(coordinates)
    # The routing solver needs integer arc costs; micro-units keep rounding small.
    integer_distances = np.rint(distances * 1_000_000).astype(np.int64)
    size = len(coordinates)
    manager = pywrapcp.RoutingIndexManager(size, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def arc_cost(source: int, target: int) -> int:
        return int(
            integer_distances[manager.IndexToNode(source), manager.IndexToNode(target)]
        )

    callback = routing.RegisterTransitCallback(arc_cost)
    routing.SetArcCostEvaluatorOfAllVehicles(callback)
    parameters = pywrapcp.DefaultRoutingSearchParameters()
    parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    parameters.solution_limit = solution_limit
    solution = routing.SolveWithParameters(parameters)
    if solution is None:
        raise RuntimeError("OR-Tools did not find a reference tour")
    index = routing.Start(0)
    tour = []
    while not routing.IsEnd(index):
        tour.append(manager.IndexToNode(index))
        index = solution.Value(routing.NextVar(index))
    return tour_length(np.asarray(tour, dtype=np.int64), distances), tour


class ReferenceCache:
    """Persist reference tours keyed by their exact coordinates."""

    def __init__(self, path: Path, solution_limit: int):
        self.path = path
        self.solution_limit = solution_limit
        self.rows: dict[str, tuple[float, list[int]]] = {}
        if path.exists():
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    if int(row["solution_limit"]) == solution_limit:
                        self.rows[row["key"]] = (
                            float(row["length"]),
                            [int(city) for city in row["tour"].split(" ")],
                        )

    def get(self, coordinates: np.ndarray) -> tuple[float, list[int]]:
        """Return a cached reference or solve and append it."""
        key = coordinate_key(coordinates)
        if key not in self.rows:
            value = solve_reference(coordinates, self.solution_limit)
            self.rows[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            exists = self.path.exists()
            with self.path.open("a", newline="") as handle:
                writer = csv.writer(handle)
                if not exists:
                    writer.writerow(("key", "solution_limit", "length", "tour"))
                writer.writerow(
                    (key, self.solution_limit, value[0], " ".join(map(str, value[1])))
                )
        return self.rows[key]
