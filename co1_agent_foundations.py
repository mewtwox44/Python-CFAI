"""
=============================================================================
CO1 — Agent Foundations & Problem Formulation
Project: Disaster Relief Resource Planner
=============================================================================
Covers:
  • Agent model (PEAS)
  • Environment types
  • Problem formulation (state / action / transition / cost)
  • Knowledge representation: graphs, trees, rule sets, constraints
  • Python essentials: functions, recursion, classes, dataclasses, typing hints
  • Core DS: dict / set / list, heaps / priority queue
  • Trace logging & step-by-step reasoning
  • Testing small algorithm units
=============================================================================
"""

from __future__ import annotations

import heapq
import logging
import unittest
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Logging / Trace Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)-8s | %(message)s",
)
log = logging.getLogger(__name__)


# ===========================================================================
# 1. PEAS DESCRIPTION
# ===========================================================================
class PEASDescription:
    """
    PEAS = Performance measure, Environment, Actuators, Sensors

    Disaster Relief Resource Planner agent:
    ┌──────────────────────┬────────────────────────────────────────────────┐
    │ Performance Measure  │ Minimise delivery time + maximise coverage;    │
    │                      │ penalise unmet critical needs                  │
    ├──────────────────────┼────────────────────────────────────────────────┤
    │ Environment          │ Road-network graph; disaster zones; warehouses │
    ├──────────────────────┼────────────────────────────────────────────────┤
    │ Actuators            │ Dispatch truck, allocate supplies, route agent │
    ├──────────────────────┼────────────────────────────────────────────────┤
    │ Sensors              │ GPS coordinates, road status, demand reports   │
    └──────────────────────┴────────────────────────────────────────────────┘
    """

    performance_measure: str = (
        "Minimise total delivery time; maximise relief coverage; "
        "penalise unmet critical needs."
    )
    environment: str = (
        "Partially-observable, multi-agent, dynamic, continuous, stochastic."
    )
    actuators: List[str] = [
        "Dispatch relief truck",
        "Allocate supply bundle",
        "Update route plan",
        "Broadcast status to other agents",
    ]
    sensors: List[str] = [
        "GPS / location feed",
        "Road-condition API",
        "Demand-severity reports from zones",
        "Weather feed",
    ]

    def display(self) -> None:
        print("\n=== PEAS Description ===")
        print(f"Performance : {self.performance_measure}")
        print(f"Environment : {self.environment}")
        print(f"Actuators   : {self.actuators}")
        print(f"Sensors     : {self.sensors}\n")


# ===========================================================================
# 2. ENVIRONMENT TYPES
# ===========================================================================
class EnvironmentTypes:
    """Characterise the disaster-relief environment along standard dimensions."""

    properties = {
        "Observability":   "Partially observable — roads may be blocked without notice",
        "Agents":          "Multi-agent — multiple trucks / NGO teams",
        "Determinism":     "Stochastic — travel times vary; supplies may spoil",
        "Episodic":        "Sequential — each delivery affects future options",
        "Dynamics":        "Dynamic — new victims arrive; roads change in real time",
        "Continuity":      "Continuous state & time; discretised for planning",
    }

    @classmethod
    def display(cls) -> None:
        print("\n=== Environment Types ===")
        for prop, desc in cls.properties.items():
            print(f"  {prop:<16}: {desc}")
        print()


# ===========================================================================
# 3. PROBLEM FORMULATION
# ===========================================================================
@dataclass(frozen=True)
class Location:
    """Immutable node in the road-network graph."""
    name: str
    latitude: float = 0.0
    longitude: float = 0.0


@dataclass(frozen=True)
class ReliefState:
    """
    State = (current location, frozenset of zones already served,
             remaining supply units)
    Frozen → hashable → usable in closed sets.
    """
    current_location: str
    served_zones: FrozenSet[str]
    supply_units: int

    def __repr__(self) -> str:  # type: ignore[override]
        return (
            f"State(loc={self.current_location}, "
            f"served={sorted(self.served_zones)}, "
            f"supply={self.supply_units})"
        )


@dataclass
class ReliefProblem:
    """
    Formal problem formulation for the Disaster Relief Resource Planner.
    """
    initial_state: ReliefState
    goal_zones: FrozenSet[str]          # all zones that must be served
    graph: Dict[str, List[Tuple[str, float]]]   # adjacency: node→[(neighbour,cost)]
    supply_per_delivery: int = 10

    # ---- Actions --------------------------------------------------------
    def actions(self, state: ReliefState) -> List[str]:
        """Return legal actions from *state*."""
        acts = []
        for neighbour, _ in self.graph.get(state.current_location, []):
            acts.append(f"MOVE_TO:{neighbour}")
        if (state.current_location in self.goal_zones
                and state.current_location not in state.served_zones
                and state.supply_units >= self.supply_per_delivery):
            acts.append(f"DELIVER_AT:{state.current_location}")
        log.debug("actions(%s) → %s", state.current_location, acts)
        return acts

    # ---- Transition model -----------------------------------------------
    def result(self, state: ReliefState, action: str) -> ReliefState:
        """Apply *action* to *state* and return the successor state."""
        if action.startswith("MOVE_TO:"):
            dest = action.split(":")[1]
            new_state = ReliefState(
                current_location=dest,
                served_zones=state.served_zones,
                supply_units=state.supply_units,
            )
        elif action.startswith("DELIVER_AT:"):
            zone = action.split(":")[1]
            new_state = ReliefState(
                current_location=state.current_location,
                served_zones=state.served_zones | {zone},
                supply_units=state.supply_units - self.supply_per_delivery,
            )
        else:
            raise ValueError(f"Unknown action: {action}")
        log.debug("result(%s, %s) → %s", state, action, new_state)
        return new_state

    # ---- Step cost -------------------------------------------------------
    def step_cost(self, state: ReliefState, action: str) -> float:
        if action.startswith("MOVE_TO:"):
            dest = action.split(":")[1]
            for neighbour, cost in self.graph.get(state.current_location, []):
                if neighbour == dest:
                    return cost
        return 1.0   # deliver action costs 1 time-unit

    # ---- Goal test -------------------------------------------------------
    def goal_test(self, state: ReliefState) -> bool:
        return self.goal_zones.issubset(state.served_zones)


# ===========================================================================
# 4. KNOWLEDGE REPRESENTATION
# ===========================================================================

# --- 4a. Graph (adjacency dict) ------------------------------------------
ROAD_NETWORK: Dict[str, List[Tuple[str, float]]] = {
    "Warehouse": [("Zone_A", 5.0), ("Zone_B", 8.0)],
    "Zone_A":    [("Warehouse", 5.0), ("Zone_C", 3.0), ("Zone_B", 4.0)],
    "Zone_B":    [("Warehouse", 8.0), ("Zone_A", 4.0), ("Zone_C", 6.0)],
    "Zone_C":    [("Zone_A", 3.0), ("Zone_B", 6.0)],
}


def display_graph(graph: Dict[str, List[Tuple[str, float]]]) -> None:
    print("\n=== Road-Network Graph (adjacency list) ===")
    for node, edges in graph.items():
        edge_str = ", ".join(f"{n}({c})" for n, c in edges)
        print(f"  {node:<12} → {edge_str}")
    print()


# --- 4b. Tree (recursive dataclass) ------------------------------------
@dataclass
class TreeNode:
    """Generic recursive tree node for plan representation."""
    label: str
    children: List["TreeNode"] = field(default_factory=list)
    cost: float = 0.0

    def add_child(self, child: "TreeNode") -> None:
        self.children.append(child)


def build_sample_plan_tree() -> TreeNode:
    root = TreeNode("Start: Warehouse")
    a = TreeNode("Drive → Zone_A", cost=5.0)
    b = TreeNode("Drive → Zone_B", cost=8.0)
    a.add_child(TreeNode("Deliver @ Zone_A", cost=1.0))
    a.add_child(TreeNode("Drive → Zone_C", cost=3.0))
    a.children[1].add_child(TreeNode("Deliver @ Zone_C", cost=1.0))
    b.add_child(TreeNode("Deliver @ Zone_B", cost=1.0))
    root.add_child(a)
    root.add_child(b)
    return root


def print_tree(node: TreeNode, indent: int = 0) -> None:
    prefix = "  " * indent + ("└─ " if indent else "")
    print(f"{prefix}{node.label}  [cost={node.cost}]")
    for child in node.children:
        print_tree(child, indent + 1)


# --- 4c. Rule set ---------------------------------------------------------
RELIEF_RULES: List[Dict] = [
    {
        "id": "R1",
        "condition": lambda state: state.supply_units < 10,
        "action": "RESTOCK",
        "description": "If supply < 10 units, return to warehouse to restock.",
    },
    {
        "id": "R2",
        "condition": lambda state: state.current_location.startswith("Zone")
                                   and state.current_location not in state.served_zones,
        "action": "DELIVER",
        "description": "If at an unserved zone, deliver supplies.",
    },
    {
        "id": "R3",
        "condition": lambda state: len(state.served_zones) == 0
                                   and state.supply_units > 0,
        "action": "PRIORITISE_CRITICAL",
        "description": "If no zones served yet, head to most critical zone first.",
    },
]


def apply_rules(state: ReliefState) -> Optional[str]:
    """Fire first matching rule (forward-chaining)."""
    for rule in RELIEF_RULES:
        if rule["condition"](state):
            log.info("Rule %s fired: %s", rule["id"], rule["description"])
            return rule["action"]
    return None


# --- 4d. Constraints (dict-of-sets style) --------------------------------
CONSTRAINTS: Dict[str, object] = {
    "max_load":        50,              # truck cannot carry more than 50 units
    "forbidden_roads": {("Zone_B", "Zone_C")},  # road closed post-disaster
    "priority_zones":  {"Zone_A", "Zone_C"},     # must be served first
    "time_window":     (0, 120),        # all deliveries within 120 minutes
}


def check_constraints(state: ReliefState, action: str) -> Tuple[bool, str]:
    """Returns (ok, reason)."""
    if action.startswith("MOVE_TO:"):
        dest = action.split(":")[1]
        pair = (state.current_location, dest)
        if pair in CONSTRAINTS["forbidden_roads"]:  # type: ignore[operator]
            return False, f"Road {pair} is forbidden post-disaster."
    if action.startswith("DELIVER_AT:"):
        if state.supply_units < 10:
            return False, "Insufficient supplies for delivery."
    return True, "OK"


# ===========================================================================
# 5. PYTHON ESSENTIALS — RECURSION & COMPLEXITY DEMO
# ===========================================================================
def recursive_path_cost(
    graph: Dict[str, List[Tuple[str, float]]],
    path: List[str],
) -> float:
    """
    Recursively sum edge costs along *path*.
    O(|path|) time, O(|path|) stack depth.
    """
    if len(path) < 2:
        return 0.0
    src, dst = path[0], path[1]
    for neighbour, cost in graph.get(src, []):
        if neighbour == dst:
            return cost + recursive_path_cost(graph, path[1:])
    raise ValueError(f"No edge {src}→{dst}")


# ===========================================================================
# 6. CORE DATA STRUCTURES DEMO
# ===========================================================================
def demo_priority_queue() -> None:
    """Min-heap priority queue — used in UCS / A*."""
    print("\n=== Priority Queue Demo ===")
    pq: List[Tuple[float, str]] = []
    heapq.heappush(pq, (5.0, "Zone_A"))
    heapq.heappush(pq, (2.0, "Zone_C"))
    heapq.heappush(pq, (8.0, "Zone_B"))
    while pq:
        cost, zone = heapq.heappop(pq)
        print(f"  Pop → {zone} (cost={cost})")


def demo_dict_set() -> None:
    """Closed-set (visited) as a Python set; cost map as dict."""
    closed: set = set()
    cost_map: Dict[str, float] = {}
    for zone, cost in [("Zone_A", 5.0), ("Zone_B", 8.0), ("Zone_C", 7.0)]:
        closed.add(zone)
        cost_map[zone] = cost
    print("\n=== Dict / Set Demo ===")
    print(f"  Closed set  : {closed}")
    print(f"  Cost map    : {cost_map}")
    print(f"  Zone_A in closed? {('Zone_A' in closed)}")


# ===========================================================================
# 7. UNIT TESTS
# ===========================================================================
class TestCO1(unittest.TestCase):

    def setUp(self) -> None:
        init = ReliefState("Warehouse", frozenset(), 50)
        goal = frozenset({"Zone_A", "Zone_B", "Zone_C"})
        self.problem = ReliefProblem(init, goal, ROAD_NETWORK)

    def test_actions_from_warehouse(self) -> None:
        state = ReliefState("Warehouse", frozenset(), 50)
        acts = self.problem.actions(state)
        self.assertIn("MOVE_TO:Zone_A", acts)
        self.assertIn("MOVE_TO:Zone_B", acts)

    def test_deliver_action(self) -> None:
        state = ReliefState("Zone_A", frozenset(), 50)
        acts = self.problem.actions(state)
        self.assertIn("DELIVER_AT:Zone_A", acts)

    def test_result_move(self) -> None:
        state = ReliefState("Warehouse", frozenset(), 50)
        new_state = self.problem.result(state, "MOVE_TO:Zone_A")
        self.assertEqual(new_state.current_location, "Zone_A")

    def test_result_deliver(self) -> None:
        state = ReliefState("Zone_A", frozenset(), 50)
        new_state = self.problem.result(state, "DELIVER_AT:Zone_A")
        self.assertIn("Zone_A", new_state.served_zones)
        self.assertEqual(new_state.supply_units, 40)

    def test_step_cost(self) -> None:
        state = ReliefState("Warehouse", frozenset(), 50)
        cost = self.problem.step_cost(state, "MOVE_TO:Zone_A")
        self.assertAlmostEqual(cost, 5.0)

    def test_goal_test_false(self) -> None:
        state = ReliefState("Zone_A", frozenset({"Zone_A"}), 40)
        self.assertFalse(self.problem.goal_test(state))

    def test_goal_test_true(self) -> None:
        state = ReliefState(
            "Zone_C",
            frozenset({"Zone_A", "Zone_B", "Zone_C"}),
            20,
        )
        self.assertTrue(self.problem.goal_test(state))

    def test_recursive_path_cost(self) -> None:
        cost = recursive_path_cost(ROAD_NETWORK, ["Warehouse", "Zone_A", "Zone_C"])
        self.assertAlmostEqual(cost, 8.0)

    def test_constraint_forbidden_road(self) -> None:
        state = ReliefState("Zone_B", frozenset(), 50)
        ok, reason = check_constraints(state, "MOVE_TO:Zone_C")
        self.assertFalse(ok)

    def test_constraint_ok(self) -> None:
        state = ReliefState("Warehouse", frozenset(), 50)
        ok, _ = check_constraints(state, "MOVE_TO:Zone_A")
        self.assertTrue(ok)


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  CO1 — Disaster Relief Resource Planner: Foundations")
    print("=" * 60)

    PEASDescription().display()
    EnvironmentTypes.display()

    display_graph(ROAD_NETWORK)

    print("\n=== Plan Tree ===")
    tree = build_sample_plan_tree()
    print_tree(tree)

    # Problem formulation walkthrough
    initial = ReliefState("Warehouse", frozenset(), 50)
    goal_zones = frozenset({"Zone_A", "Zone_B", "Zone_C"})
    problem = ReliefProblem(initial, goal_zones, ROAD_NETWORK)

    print("\n=== Problem Formulation Trace ===")
    state = initial
    for action in ["MOVE_TO:Zone_A", "DELIVER_AT:Zone_A", "MOVE_TO:Zone_C", "DELIVER_AT:Zone_C"]:
        ok, reason = check_constraints(state, action)
        if ok:
            cost = problem.step_cost(state, action)
            state = problem.result(state, action)
            log.info("✓ %s (cost=%.1f) → %s", action, cost, state)
        else:
            log.warning("✗ %s blocked: %s", action, reason)

    print(f"\n  Goal reached? {problem.goal_test(state)}")

    # Rule firing
    rule_action = apply_rules(state)
    print(f"\n  Rule-based suggestion: {rule_action}")

    demo_priority_queue()
    demo_dict_set()

    # Unit tests
    print("\n=== Running Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCO1)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == "__main__":
    main()
