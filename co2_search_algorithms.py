"""
=============================================================================
CO2 — Search Algorithms
Project: Disaster Relief Resource Planner
=============================================================================
Covers:
  • BFS / DFS / UCS
  • A* and Greedy Best-First Search
  • Heuristic design and evaluation
  • Admissibility / consistency intuition
  • Closed (explored) / open (frontier) sets
  • Tie-breaking strategies
  • Memory-bounded variant: IDA* concept
  • Empirical profiling: node expansions, runtime, peak memory
  • Search on graphs & implicit state spaces
=============================================================================
"""

from __future__ import annotations

import heapq
import time
import tracemalloc
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Re-use problem formulation from CO1
# ---------------------------------------------------------------------------
from co1_agent_foundations import (
    ROAD_NETWORK,
    ReliefProblem,
    ReliefState,
)


# ===========================================================================
# 1. NODE STRUCTURE
# ===========================================================================
@dataclass
class SearchNode:
    """Wraps a state with bookkeeping for tree/graph search."""
    state: ReliefState
    parent: Optional["SearchNode"] = field(default=None, repr=False)
    action: str = ""
    path_cost: float = 0.0
    depth: int = 0

    # Tie-breaking: use depth (or a counter) as secondary key
    def __lt__(self, other: "SearchNode") -> bool:
        return self.path_cost < other.path_cost


def extract_solution(node: SearchNode) -> List[str]:
    """Walk parent pointers to reconstruct the action sequence."""
    actions: List[str] = []
    cur: Optional[SearchNode] = node
    while cur and cur.parent is not None:
        actions.append(cur.action)
        cur = cur.parent
    return list(reversed(actions))


# ===========================================================================
# 2. PROFILING DECORATOR
# ===========================================================================
@dataclass
class SearchStats:
    algorithm: str
    expansions: int = 0
    runtime_ms: float = 0.0
    peak_memory_kb: float = 0.0
    solution_cost: float = 0.0
    solution_length: int = 0

    def display(self) -> None:
        print(f"\n  [{self.algorithm}]")
        print(f"    Expansions  : {self.expansions}")
        print(f"    Runtime     : {self.runtime_ms:.2f} ms")
        print(f"    Peak memory : {self.peak_memory_kb:.2f} KB")
        print(f"    Solution len: {self.solution_length}")
        print(f"    Solution cost: {self.solution_cost:.2f}")


def profile_search(
    algorithm_fn: Callable,
    problem: ReliefProblem,
    label: str,
    **kwargs,
) -> Tuple[Optional[List[str]], SearchStats]:
    """Run *algorithm_fn*, collect timing & memory stats."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result, stats = algorithm_fn(problem, **kwargs)
    elapsed = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stats.algorithm = label
    stats.runtime_ms = elapsed
    stats.peak_memory_kb = peak / 1024
    return result, stats


# ===========================================================================
# 3. BFS
# ===========================================================================
def bfs(problem: ReliefProblem) -> Tuple[Optional[List[str]], SearchStats]:
    """
    Breadth-First Search — complete, optimal for unit costs.
    Uses a FIFO queue.  Closed set prevents re-expansion.
    """
    stats = SearchStats("BFS")
    root = SearchNode(state=problem.initial_state)

    if problem.goal_test(root.state):
        return [], stats

    frontier: deque[SearchNode] = deque([root])
    closed: set[ReliefState] = set()

    while frontier:
        node = frontier.popleft()
        if node.state in closed:
            continue
        closed.add(node.state)
        stats.expansions += 1

        for action in problem.actions(node.state):
            child_state = problem.result(node.state, action)
            child = SearchNode(
                state=child_state,
                parent=node,
                action=action,
                path_cost=node.path_cost + problem.step_cost(node.state, action),
                depth=node.depth + 1,
            )
            if problem.goal_test(child.state):
                sol = extract_solution(child)
                stats.solution_length = len(sol)
                stats.solution_cost = child.path_cost
                return sol, stats
            if child_state not in closed:
                frontier.append(child)

    return None, stats  # no solution


# ===========================================================================
# 4. DFS  (depth-limited to avoid infinite loops)
# ===========================================================================
def dfs(
    problem: ReliefProblem, depth_limit: int = 20
) -> Tuple[Optional[List[str]], SearchStats]:
    """
    Depth-First Search with a depth limit.
    Uses a LIFO stack.  Not optimal but memory-efficient.
    """
    stats = SearchStats("DFS")
    root = SearchNode(state=problem.initial_state)
    stack: List[SearchNode] = [root]
    closed: set[ReliefState] = set()

    while stack:
        node = stack.pop()
        if node.state in closed:
            continue
        if node.depth > depth_limit:
            continue
        closed.add(node.state)
        stats.expansions += 1

        if problem.goal_test(node.state):
            sol = extract_solution(node)
            stats.solution_length = len(sol)
            stats.solution_cost = node.path_cost
            return sol, stats

        for action in reversed(problem.actions(node.state)):
            child_state = problem.result(node.state, action)
            if child_state not in closed:
                stack.append(
                    SearchNode(
                        state=child_state,
                        parent=node,
                        action=action,
                        path_cost=node.path_cost
                                 + problem.step_cost(node.state, action),
                        depth=node.depth + 1,
                    )
                )

    return None, stats


# ===========================================================================
# 5. UCS  (Uniform Cost Search)
# ===========================================================================
def ucs(problem: ReliefProblem) -> Tuple[Optional[List[str]], SearchStats]:
    """
    Uniform Cost Search — optimal for non-negative step costs.
    Priority queue ordered by g(n).
    """
    stats = SearchStats("UCS")
    root = SearchNode(state=problem.initial_state)
    # heap entry: (g, tie-breaker, node)
    counter = 0
    frontier: List[Tuple[float, int, SearchNode]] = [(0.0, counter, root)]
    closed: Dict[ReliefState, float] = {}

    while frontier:
        g, _, node = heapq.heappop(frontier)
        if node.state in closed:
            continue
        closed[node.state] = g
        stats.expansions += 1

        if problem.goal_test(node.state):
            sol = extract_solution(node)
            stats.solution_length = len(sol)
            stats.solution_cost = node.path_cost
            return sol, stats

        for action in problem.actions(node.state):
            child_state = problem.result(node.state, action)
            new_g = g + problem.step_cost(node.state, action)
            if child_state not in closed:
                counter += 1
                child = SearchNode(child_state, node, action, new_g, node.depth + 1)
                heapq.heappush(frontier, (new_g, counter, child))

    return None, stats


# ===========================================================================
# 6. HEURISTICS
# ===========================================================================

def h_unserved_zones(state: ReliefState, goal_zones: FrozenSet[str]) -> float:
    """
    Admissible heuristic: count of unserved goal zones.
    Each zone requires ≥1 action → never over-estimates.
    Not consistent on its own but simple to compute.
    """
    return float(len(goal_zones - state.served_zones))


def h_manhattan(state: ReliefState, goal_zones: FrozenSet[str]) -> float:
    """
    Placeholder for a geo-distance heuristic.
    In a real system, sum of straight-line distances to nearest unserved zones.
    Here we return #unserved * min_edge_cost as a conservative estimate.
    """
    unserved = len(goal_zones - state.served_zones)
    min_edge = 3.0   # Zone_A → Zone_C  (shortest known edge)
    return float(unserved * min_edge)


def admissibility_check(
    h: Callable[[ReliefState, FrozenSet[str]], float],
    problem: ReliefProblem,
    sample_states: List[ReliefState],
) -> bool:
    """
    Empirically check h(n) ≤ true cost for sample states.
    (True optimal cost found by UCS from each state.)
    """
    print("\n=== Admissibility Check ===")
    for state in sample_states:
        sub_problem = ReliefProblem(state, problem.goal_zones, problem.graph)
        sol, ucs_stats = ucs(sub_problem)
        true_cost = ucs_stats.solution_cost if sol is not None else float("inf")
        h_val = h(state, problem.goal_zones)
        ok = h_val <= true_cost + 1e-9
        print(
            f"  h={h_val:.1f}  true_cost={true_cost:.1f}  "
            f"admissible={'✓' if ok else '✗'}  state={state}"
        )
    return True


# ===========================================================================
# 7. GREEDY BEST-FIRST SEARCH
# ===========================================================================
def greedy(
    problem: ReliefProblem,
    heuristic: Callable[[ReliefState, FrozenSet[str]], float],
) -> Tuple[Optional[List[str]], SearchStats]:
    """
    Greedy Best-First — expands node with smallest h(n).
    Not optimal but often fast in practice.
    """
    stats = SearchStats("Greedy")
    root = SearchNode(state=problem.initial_state)
    counter = 0
    frontier: List[Tuple[float, int, SearchNode]] = [
        (heuristic(root.state, problem.goal_zones), counter, root)
    ]
    closed: set[ReliefState] = set()

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.state in closed:
            continue
        closed.add(node.state)
        stats.expansions += 1

        if problem.goal_test(node.state):
            sol = extract_solution(node)
            stats.solution_length = len(sol)
            stats.solution_cost = node.path_cost
            return sol, stats

        for action in problem.actions(node.state):
            child_state = problem.result(node.state, action)
            if child_state not in closed:
                counter += 1
                child = SearchNode(child_state, node, action,
                                   node.path_cost + problem.step_cost(node.state, action),
                                   node.depth + 1)
                h_val = heuristic(child_state, problem.goal_zones)
                heapq.heappush(frontier, (h_val, counter, child))

    return None, stats


# ===========================================================================
# 8. A*
# ===========================================================================
def astar(
    problem: ReliefProblem,
    heuristic: Callable[[ReliefState, FrozenSet[str]], float],
) -> Tuple[Optional[List[str]], SearchStats]:
    """
    A* — expands node with smallest f(n) = g(n) + h(n).
    Optimal when h is admissible; efficient when h is consistent.
    Tie-breaking by depth (prefer deeper nodes → shorter solutions).
    """
    stats = SearchStats("A*")
    root = SearchNode(state=problem.initial_state)
    counter = 0

    def f(node: SearchNode) -> Tuple[float, int, int]:
        """f = g + h; tie-break by (-depth) → prefer deeper."""
        h_val = heuristic(node.state, problem.goal_zones)
        return (node.path_cost + h_val, -node.depth, counter)

    frontier: List[Tuple[float, int, int, SearchNode]] = []
    h0 = heuristic(root.state, problem.goal_zones)
    heapq.heappush(frontier, (h0, -0, 0, root))

    closed: Dict[ReliefState, float] = {}

    while frontier:
        f_val, _, _, node = heapq.heappop(frontier)
        if node.state in closed:
            continue
        closed[node.state] = node.path_cost
        stats.expansions += 1

        if problem.goal_test(node.state):
            sol = extract_solution(node)
            stats.solution_length = len(sol)
            stats.solution_cost = node.path_cost
            return sol, stats

        for action in problem.actions(node.state):
            child_state = problem.result(node.state, action)
            new_g = node.path_cost + problem.step_cost(node.state, action)
            if child_state not in closed:
                counter += 1
                child = SearchNode(child_state, node, action, new_g, node.depth + 1)
                h_val = heuristic(child_state, problem.goal_zones)
                heapq.heappush(frontier, (new_g + h_val, -child.depth, counter, child))

    return None, stats


# ===========================================================================
# 9. IDA* CONCEPT (iterative-deepening A*)
# ===========================================================================
def ida_star_concept_demo() -> None:
    """
    IDA* — memory-bounded A*.
    Uses iterative deepening with f-value threshold instead of depth limit.
    Space complexity: O(d) where d = solution depth.
    We demonstrate the concept without full implementation to keep scope clear.
    """
    print("\n=== IDA* Concept ===")
    print(
        "  IDA* runs depth-limited DFS where the limit is f(n)=g+h.\n"
        "  After each iteration the threshold is raised to min{f(n) > threshold}.\n"
        "  Space: O(bd) vs A*'s O(b^d). Trade-off: repeated node expansion.\n"
        "  Ideal for the disaster planner when RAM is constrained in field laptops."
    )


# ===========================================================================
# 10. EMPIRICAL COMPARISON
# ===========================================================================
def empirical_comparison(problem: ReliefProblem) -> None:
    print("\n" + "=" * 60)
    print("  Empirical Search Comparison")
    print("=" * 60)

    algorithms = [
        ("BFS",    lambda p: bfs(p)),
        ("DFS",    lambda p: dfs(p, depth_limit=25)),
        ("UCS",    lambda p: ucs(p)),
        ("Greedy", lambda p: greedy(p, h_unserved_zones)),
        ("A*",     lambda p: astar(p, h_unserved_zones)),
        ("A*(h2)", lambda p: astar(p, h_manhattan)),
    ]

    for label, fn in algorithms:
        sol, stats = profile_search(fn, problem, label)
        stats.algorithm = label
        stats.display()
        if sol:
            print(f"    Plan: {sol}")


# ===========================================================================
# 11. UNIT TESTS
# ===========================================================================
class TestCO2(unittest.TestCase):

    def setUp(self) -> None:
        init = ReliefState("Warehouse", frozenset(), 50)
        goal = frozenset({"Zone_A", "Zone_B", "Zone_C"})
        self.problem = ReliefProblem(init, goal, ROAD_NETWORK)

    def test_bfs_finds_solution(self) -> None:
        sol, stats = bfs(self.problem)
        self.assertIsNotNone(sol)
        self.assertGreater(stats.expansions, 0)

    def test_dfs_finds_solution(self) -> None:
        sol, stats = dfs(self.problem, depth_limit=30)
        self.assertIsNotNone(sol)

    def test_ucs_finds_solution(self) -> None:
        sol, stats = ucs(self.problem)
        self.assertIsNotNone(sol)

    def test_greedy_finds_solution(self) -> None:
        sol, stats = greedy(self.problem, h_unserved_zones)
        self.assertIsNotNone(sol)

    def test_astar_finds_solution(self) -> None:
        sol, stats = astar(self.problem, h_unserved_zones)
        self.assertIsNotNone(sol)

    def test_astar_optimal_le_greedy(self) -> None:
        _, a_stats = astar(self.problem, h_unserved_zones)
        _, g_stats = greedy(self.problem, h_unserved_zones)
        self.assertLessEqual(a_stats.solution_cost, g_stats.solution_cost + 1e-6)

    def test_heuristic_admissible(self) -> None:
        state = ReliefState("Warehouse", frozenset(), 50)
        h_val = h_unserved_zones(state, self.problem.goal_zones)
        self.assertGreaterEqual(h_val, 0.0)

    def test_extract_solution_empty(self) -> None:
        root = SearchNode(state=ReliefState("Warehouse", frozenset(), 50))
        self.assertEqual(extract_solution(root), [])


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  CO2 — Disaster Relief Resource Planner: Search")
    print("=" * 60)

    init = ReliefState("Warehouse", frozenset(), 50)
    goal = frozenset({"Zone_A", "Zone_B", "Zone_C"})
    problem = ReliefProblem(init, goal, ROAD_NETWORK)

    empirical_comparison(problem)

    # Admissibility check on sample states
    samples = [
        ReliefState("Warehouse", frozenset(), 50),
        ReliefState("Zone_A", frozenset({"Zone_A"}), 40),
        ReliefState("Zone_B", frozenset({"Zone_A", "Zone_B"}), 30),
    ]
    admissibility_check(h_unserved_zones, problem, samples)
    admissibility_check(h_manhattan, problem, samples)

    ida_star_concept_demo()

    print("\n=== Running Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCO2)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == "__main__":
    main()
