"""
=============================================================================
CO4 — Adversarial & Decision-Theoretic Reasoning
Project: Disaster Relief Resource Planner
=============================================================================
Covers:
  • Utility functions
  • Minimax algorithm
  • Alpha-Beta Pruning
  • Evaluation functions & depth limits
  • Iterative deepening concept for game trees
  • Stochastic decisions overview (Expectimax concept)
  • Bounded rationality
  • Policy selection
  • Multi-agent reasoning basics
=============================================================================

Scenario:
  Two agents compete over limited fuel/supply allocations:
  • MAX agent  = our Disaster Relief Coordinator (maximises lives saved)
  • MIN agent  = Adversarial Budget-Cutter (minimises resource spend)

  The game tree represents sequential allocation decisions over 3 rounds.
=============================================================================
"""

from __future__ import annotations

import math
import random
import time
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


# ===========================================================================
# 1. GAME STATE
# ===========================================================================
@dataclass(frozen=True)
class AllocationState:
    """
    State of the relief-allocation negotiation game.
    round         : current decision round (0..max_rounds)
    budget_left   : remaining supply budget
    zones_covered : number of zones currently covered
    is_max_turn   : True if it's the Relief Coordinator's turn
    """
    round: int
    budget_left: int
    zones_covered: int
    is_max_turn: bool

    def __repr__(self) -> str:
        agent = "MAX" if self.is_max_turn else "MIN"
        return (f"Round={self.round} Budget={self.budget_left} "
                f"Covered={self.zones_covered} Turn={agent}")


MAX_ROUNDS = 4
ZONE_COUNT = 4


# ===========================================================================
# 2. GAME PROBLEM
# ===========================================================================
class AllocationGame:
    """
    Terminal test, utility, actions, result for the allocation game.
    """

    def is_terminal(self, state: AllocationState) -> bool:
        return state.round >= MAX_ROUNDS or state.budget_left <= 0

    # ---- Utility function -------------------------------------------------
    def utility(self, state: AllocationState) -> float:
        """
        MAX wants zones covered; MIN wants budget preserved.
        Score = zones_covered * 10 - (initial_budget - budget_left)
        """
        initial_budget = 100
        lives_value = state.zones_covered * 10.0
        cost_penalty = (initial_budget - state.budget_left) * 0.5
        return lives_value - cost_penalty

    # ---- Evaluation function (at non-terminal nodes under depth limit) ---
    def evaluate(self, state: AllocationState) -> float:
        """
        Heuristic evaluation: estimate utility without full search.
        Uses zones_covered normalised by remaining rounds.
        """
        rounds_left = MAX_ROUNDS - state.round
        coverage_rate = state.zones_covered / max(state.round, 1)
        projected = state.zones_covered + coverage_rate * rounds_left
        return projected * 10.0 - (100 - state.budget_left) * 0.5

    # ---- Actions ---------------------------------------------------------
    def actions(self, state: AllocationState) -> List[str]:
        if self.is_terminal(state):
            return []
        if state.is_max_turn:
            # Relief coordinator can allocate big/medium/small budget
            return ["ALLOCATE_HIGH", "ALLOCATE_MEDIUM", "ALLOCATE_LOW"]
        else:
            # Budget cutter can veto, reduce, or approve
            return ["VETO", "REDUCE", "APPROVE"]

    # ---- Result ----------------------------------------------------------
    def result(self, state: AllocationState, action: str) -> AllocationState:
        budget = state.budget_left
        covered = state.zones_covered

        if action == "ALLOCATE_HIGH":
            budget -= 30; covered = min(covered + 2, ZONE_COUNT)
        elif action == "ALLOCATE_MEDIUM":
            budget -= 20; covered = min(covered + 1, ZONE_COUNT)
        elif action == "ALLOCATE_LOW":
            budget -= 10; covered = covered  # no new coverage

        elif action == "VETO":
            covered = max(covered - 1, 0)   # reversal of last gain
        elif action == "REDUCE":
            budget += 10   # reclaims some budget but no coverage loss
        elif action == "APPROVE":
            pass   # no change

        return AllocationState(
            round=state.round + (0 if state.is_max_turn else 1),
            budget_left=max(budget, 0),
            zones_covered=covered,
            is_max_turn=not state.is_max_turn,
        )


# ===========================================================================
# 3. MINIMAX
# ===========================================================================
@dataclass
class MinimaxStats:
    nodes_visited: int = 0
    prunings: int = 0


def minimax(
    game: AllocationGame,
    state: AllocationState,
    stats: MinimaxStats,
    depth_limit: int = 6,
) -> Tuple[float, Optional[str]]:
    """
    Standard Minimax with depth limit.
    Returns (value, best_action).
    """
    stats.nodes_visited += 1

    if game.is_terminal(state) or depth_limit == 0:
        return game.utility(state) if game.is_terminal(state) else game.evaluate(state), None

    if state.is_max_turn:
        best_val = -math.inf
        best_act = None
        for action in game.actions(state):
            child = game.result(state, action)
            val, _ = minimax(game, child, stats, depth_limit - 1)
            if val > best_val:
                best_val = val
                best_act = action
        return best_val, best_act

    else:   # MIN turn
        best_val = math.inf
        best_act = None
        for action in game.actions(state):
            child = game.result(state, action)
            val, _ = minimax(game, child, stats, depth_limit - 1)
            if val < best_val:
                best_val = val
                best_act = action
        return best_val, best_act


# ===========================================================================
# 4. ALPHA-BETA PRUNING
# ===========================================================================
def alpha_beta(
    game: AllocationGame,
    state: AllocationState,
    alpha: float,
    beta: float,
    stats: MinimaxStats,
    depth_limit: int = 6,
) -> Tuple[float, Optional[str]]:
    """
    Alpha-Beta Pruning — same result as Minimax but skips irrelevant branches.
    alpha : lower bound on MAX's guaranteed score
    beta  : upper bound on MIN's guaranteed score
    Prune when alpha ≥ beta.
    """
    stats.nodes_visited += 1

    if game.is_terminal(state) or depth_limit == 0:
        return game.utility(state) if game.is_terminal(state) else game.evaluate(state), None

    if state.is_max_turn:
        best_val = -math.inf
        best_act = None
        for action in game.actions(state):
            child = game.result(state, action)
            val, _ = alpha_beta(game, child, alpha, beta, stats, depth_limit - 1)
            if val > best_val:
                best_val = val
                best_act = action
            alpha = max(alpha, best_val)
            if alpha >= beta:
                stats.prunings += 1
                break  # β-cutoff
        return best_val, best_act

    else:
        best_val = math.inf
        best_act = None
        for action in game.actions(state):
            child = game.result(state, action)
            val, _ = alpha_beta(game, child, alpha, beta, stats, depth_limit - 1)
            if val < best_val:
                best_val = val
                best_act = action
            beta = min(beta, best_val)
            if alpha >= beta:
                stats.prunings += 1
                break  # α-cutoff
        return best_val, best_act


# ===========================================================================
# 5. ITERATIVE DEEPENING MINIMAX (concept)
# ===========================================================================
def iterative_deepening_minimax(
    game: AllocationGame,
    state: AllocationState,
    max_depth: int = 6,
    time_limit_ms: float = 500.0,
) -> Tuple[float, Optional[str], int]:
    """
    Iterative deepening: run Minimax at increasing depths.
    Returns best result found within time budget.
    """
    best_val, best_act = 0.0, None
    reached_depth = 0
    t0 = time.perf_counter()

    for depth in range(1, max_depth + 1):
        elapsed = (time.perf_counter() - t0) * 1000
        if elapsed > time_limit_ms:
            break
        stats = MinimaxStats()
        val, act = alpha_beta(game, state, -math.inf, math.inf, stats, depth)
        best_val, best_act = val, act
        reached_depth = depth
        print(f"  Depth {depth}: value={val:.2f}  action={act}  "
              f"nodes={stats.nodes_visited}  prunings={stats.prunings}")

    return best_val, best_act, reached_depth


# ===========================================================================
# 6. EXPECTIMAX (stochastic decisions)
# ===========================================================================
def expectimax(
    game: AllocationGame,
    state: AllocationState,
    stats: MinimaxStats,
    depth_limit: int = 4,
) -> Tuple[float, Optional[str]]:
    """
    Expectimax: MIN is replaced by a CHANCE node taking expectation.
    Models scenarios where the 'adversary' is actually random (flood routes,
    road blockage probability, etc.).
    """
    stats.nodes_visited += 1

    if game.is_terminal(state) or depth_limit == 0:
        return game.utility(state) if game.is_terminal(state) else game.evaluate(state), None

    if state.is_max_turn:
        best_val = -math.inf
        best_act = None
        for action in game.actions(state):
            child = game.result(state, action)
            val, _ = expectimax(game, child, stats, depth_limit - 1)
            if val > best_val:
                best_val = val
                best_act = action
        return best_val, best_act

    else:  # CHANCE node
        acts = game.actions(state)
        if not acts:
            return game.utility(state), None
        prob = 1.0 / len(acts)   # uniform distribution
        expected = sum(
            prob * expectimax(game, game.result(state, a), stats, depth_limit - 1)[0]
            for a in acts
        )
        return expected, None


# ===========================================================================
# 7. POLICY SELECTION & BOUNDED RATIONALITY
# ===========================================================================
def policy_selection_demo(game: AllocationGame, state: AllocationState) -> None:
    print("\n=== Policy Selection ===")

    policies: Dict[str, Callable] = {
        "Greedy  ": lambda: (game.actions(state)[0] if game.actions(state) else None),
        "Random  ": lambda: (random.choice(game.actions(state)) if game.actions(state) else None),
        "Minimax ": lambda: minimax(game, state, MinimaxStats(), depth_limit=4)[1],
        "AlphaBeta": lambda: alpha_beta(game, state, -math.inf, math.inf, MinimaxStats(), depth_limit=4)[1],
    }

    for name, policy_fn in policies.items():
        t0 = time.perf_counter()
        action = policy_fn()
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  {name}: action={action:<18} ({elapsed:.2f}ms)")

    print(
        "\n  Bounded Rationality: in a real disaster scenario the planner\n"
        "  has <1 second to decide. Iterative deepening alpha-beta gives\n"
        "  the best action achievable within the time budget."
    )


# ===========================================================================
# 8. MULTI-AGENT REASONING
# ===========================================================================
def multi_agent_simulation(
    game: AllocationGame,
    initial: AllocationState,
    rounds: int = 4,
) -> None:
    """Simulate alternating MAX/MIN decisions using alpha-beta."""
    print("\n=== Multi-Agent Simulation ===")
    state = initial
    total_utility = 0.0

    for r in range(rounds):
        if game.is_terminal(state):
            break
        stats = MinimaxStats()
        val, action = alpha_beta(game, state, -math.inf, math.inf, stats, depth_limit=3)
        agent = "MAX (Coordinator)" if state.is_max_turn else "MIN (Budget-Cutter)"
        print(f"  Round {r+1}: {agent} plays {action:<16} → utility={val:.2f}  "
              f"nodes={stats.nodes_visited}  prunings={stats.prunings}")
        if action:
            state = game.result(state, action)

    print(f"\n  Final state: {state}")
    print(f"  Final utility: {game.utility(state):.2f}")


# ===========================================================================
# 9. UNIT TESTS
# ===========================================================================
class TestCO4(unittest.TestCase):

    def setUp(self) -> None:
        self.game = AllocationGame()
        self.init = AllocationState(0, 100, 0, True)

    def test_minimax_returns_action(self) -> None:
        _, act = minimax(self.game, self.init, MinimaxStats(), depth_limit=3)
        self.assertIsNotNone(act)

    def test_alpha_beta_same_result_as_minimax(self) -> None:
        s_mm = MinimaxStats()
        s_ab = MinimaxStats()
        val_mm, act_mm = minimax(self.game, self.init, s_mm, depth_limit=4)
        val_ab, act_ab = alpha_beta(self.game, self.init, -math.inf, math.inf, s_ab, depth_limit=4)
        self.assertAlmostEqual(val_mm, val_ab, places=3)

    def test_alpha_beta_fewer_nodes_than_minimax(self) -> None:
        s_mm = MinimaxStats()
        s_ab = MinimaxStats()
        minimax(self.game, self.init, s_mm, depth_limit=5)
        alpha_beta(self.game, self.init, -math.inf, math.inf, s_ab, depth_limit=5)
        self.assertLessEqual(s_ab.nodes_visited, s_mm.nodes_visited)

    def test_prunings_occur(self) -> None:
        s_ab = MinimaxStats()
        alpha_beta(self.game, self.init, -math.inf, math.inf, s_ab, depth_limit=5)
        self.assertGreater(s_ab.prunings, 0)

    def test_utility_positive_when_zones_covered(self) -> None:
        # 4 zones at 10 each = 40, cost = (100-80)*0.5 = 10, net = 30
        state = AllocationState(4, 80, 4, True)
        self.assertGreater(self.game.utility(state), 0)

    def test_expectimax_runs(self) -> None:
        val, _ = expectimax(self.game, self.init, MinimaxStats(), depth_limit=3)
        self.assertIsInstance(val, float)

    def test_terminal_state(self) -> None:
        state = AllocationState(MAX_ROUNDS, 0, 2, True)
        self.assertTrue(self.game.is_terminal(state))

    def test_is_not_terminal(self) -> None:
        self.assertFalse(self.game.is_terminal(self.init))


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  CO4 — Disaster Relief Planner: Adversarial Reasoning")
    print("=" * 60)

    game = AllocationGame()
    init = AllocationState(round=0, budget_left=100, zones_covered=0, is_max_turn=True)

    # Minimax vs Alpha-Beta comparison
    print("\n--- Minimax vs Alpha-Beta (depth=5) ---")
    for label, fn in [
        ("Minimax  ", lambda: minimax(game, init, MinimaxStats(), 5)),
        ("AlphaBeta", lambda: alpha_beta(game, init, -math.inf, math.inf, MinimaxStats(), 5)),
    ]:
        t0 = time.perf_counter()
        val, act = fn()
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  {label}: value={val:.2f}  action={act}  time={elapsed:.2f}ms")

    # Iterative deepening
    print("\n--- Iterative Deepening Alpha-Beta ---")
    iterative_deepening_minimax(game, init, max_depth=6, time_limit_ms=300.0)

    # Expectimax
    print("\n--- Expectimax (stochastic MIN) ---")
    val_ex, act_ex = expectimax(game, init, MinimaxStats(), depth_limit=4)
    print(f"  Expectimax: value={val_ex:.2f}  action={act_ex}")

    # Policy selection
    random.seed(7)
    policy_selection_demo(game, init)

    # Multi-agent simulation
    multi_agent_simulation(game, init, rounds=4)

    # Unit tests
    print("\n=== Running Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCO4)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == "__main__":
    main()
