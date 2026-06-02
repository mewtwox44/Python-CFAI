"""
=============================================================================
CO6 — Integrated Hybrid AI Architecture
Project: Disaster Relief Resource Planner
=============================================================================
Covers:
  • Combines Search + CSP + Probabilistic Inference + Decision Logic
  • Hybrid architecture: Rule engine + Search + Probabilistic layer
  • Explainable reasoning traces
  • Performance engineering and failure analysis
  • Ethics / Limitations: bias in heuristics, uncertainty miscalibration
  • Readiness bridge toward ML / DL / NLP / GenAI
=============================================================================
"""

from __future__ import annotations

import math
import random
import time
import tracemalloc
import unittest
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Import all previous CO modules
# ---------------------------------------------------------------------------
from co1_agent_foundations import (
    CONSTRAINTS,
    ROAD_NETWORK,
    ReliefProblem,
    ReliefState,
    apply_rules,
    check_constraints,
)
from co2_search_algorithms import (
    SearchStats,
    astar,
    h_unserved_zones,
    profile_search,
)
from co3_csp import build_relief_csp, backtracking_search
from co4_adversarial import (
    AllocationGame,
    AllocationState,
    alpha_beta,
    MinimaxStats,
)
from co5_probabilistic import (
    BayesianNetwork,
    BayesRule,
    HMMZoneTracker,
    expected_utility_decision,
    sensor_fusion_demo,
)


# ===========================================================================
# 1. HYBRID AGENT ARCHITECTURE
# ===========================================================================
@dataclass
class HybridAgentConfig:
    """
    Configuration for the Hybrid Disaster Relief Agent.
    Layers (applied in order):
      1. Rule engine     — fast, deterministic reflex actions
      2. Probabilistic   — update beliefs from sensor data
      3. CSP scheduler   — assign trucks to zones/slots
      4. A* planner      — find optimal route for each truck
      5. Decision logic  — game-theoretic resource allocation
    """
    use_rules:       bool = True
    use_bayes:       bool = True
    use_csp:         bool = True
    use_search:      bool = True
    use_game_theory: bool = True
    search_depth:    int  = 6
    csp_mrv:         bool = True
    trace:           bool = True   # verbose reasoning trace


@dataclass
class AgentDecision:
    """Complete output of one agent reasoning cycle."""
    rule_action:      Optional[str]                     = None
    schedule:         Optional[Dict[str, Tuple]]        = None
    route:            Optional[List[str]]               = None
    route_cost:       float                             = 0.0
    allocation_action: Optional[str]                   = None
    belief_critical:  float                             = 0.0
    road_blocked_prob: float                            = 0.0
    reasoning_trace:  List[str]                         = field(default_factory=list)
    warnings:         List[str]                         = field(default_factory=list)

    def display(self) -> None:
        print("\n╔══════════════════════════════════════════════╗")
        print("║         HYBRID AGENT DECISION REPORT         ║")
        print("╠══════════════════════════════════════════════╣")
        print(f"║  Rule action       : {str(self.rule_action):<24}║")
        print(f"║  Route             : {str(self.route):<24}║")
        print(f"║  Route cost        : {self.route_cost:<24.2f}║")
        print(f"║  Allocation action : {str(self.allocation_action):<24}║")
        print(f"║  P(Zone Critical)  : {self.belief_critical:<24.4f}║")
        print(f"║  P(Road Blocked)   : {self.road_blocked_prob:<24.4f}║")
        print("╠══════════════════════════════════════════════╣")
        print("║  Reasoning Trace:                            ║")
        for step in self.reasoning_trace:
            print(f"║    {step:<44}║")
        if self.warnings:
            print("╠══════════════════════════════════════════════╣")
            print("║  ⚠ Warnings:                                 ║")
            for w in self.warnings:
                print(f"║    {w:<44}║")
        print("╚══════════════════════════════════════════════╝")


# ===========================================================================
# 2. HYBRID AGENT
# ===========================================================================
class DisasterReliefHybridAgent:
    """
    Full hybrid agent that chains all AI components.
    """

    def __init__(self, config: HybridAgentConfig) -> None:
        self.config = config
        self.bn = BayesianNetwork()
        self.bayes = BayesRule()
        self.hmm = HMMZoneTracker()
        self.game = AllocationGame()
        self.perf_log: List[Dict] = []

    def _trace(self, decision: AgentDecision, msg: str) -> None:
        if self.config.trace:
            decision.reasoning_trace.append(msg)

    # ------------------------------------------------------------------
    def reason(
        self,
        current_state: ReliefState,
        sensor_positive: bool,
        weather_bad: bool,
        hmm_observations: List[str],
        game_state: AllocationState,
    ) -> AgentDecision:
        """
        Full reasoning cycle. Returns an AgentDecision with all components.
        """
        decision = AgentDecision()
        t_start = time.perf_counter()
        tracemalloc.start()

        # ── LAYER 1: Rule Engine ──────────────────────────────────────
        if self.config.use_rules:
            rule_act = apply_rules(current_state)
            decision.rule_action = rule_act
            self._trace(decision, f"[Rules] Fired: {rule_act}")
            if rule_act == "RESTOCK":
                decision.warnings.append("Supply critical — restock before next delivery")

        # ── LAYER 2: Probabilistic Reasoning ─────────────────────────
        if self.config.use_bayes:
            posterior = self.bayes.posterior(sensor_positive)
            p_critical = posterior["P(Damaged | Sensor)"]
            decision.belief_critical = p_critical
            self._trace(decision, f"[Bayes] P(Critical|Sensor)={p_critical:.3f}")

            p_road = self.bn.p_road_blocked(weather_bad, sensor_positive)
            decision.road_blocked_prob = p_road
            self._trace(decision, f"[BN] P(RoadBlocked|W={weather_bad},D={sensor_positive})={p_road:.3f}")

            # HMM zone tracking
            hmm_history = self.hmm.forward(hmm_observations)
            final_belief = hmm_history[-1]
            self._trace(decision,
                f"[HMM] After obs={hmm_observations[-2:]}: "
                f"P(CRITICAL)={final_belief['CRITICAL']:.3f}")

            if p_critical > 0.7:
                decision.warnings.append(
                    f"High damage probability ({p_critical:.2f}) — prioritise zone"
                )

        # ── LAYER 3: CSP Scheduling ───────────────────────────────────
        if self.config.use_csp:
            csp = build_relief_csp()
            sol, csp_stats = backtracking_search(
                csp, use_mrv=self.config.csp_mrv, use_lcv=True, use_forward_checking=True
            )
            decision.schedule = sol
            self._trace(decision,
                f"[CSP] Schedule: {sol}  backtracks={csp_stats.backtracks}")
            if sol is None:
                decision.warnings.append("CSP: No valid truck schedule found!")

        # ── LAYER 4: A* Route Planning ────────────────────────────────
        if self.config.use_search:
            goal = frozenset({"Zone_A", "Zone_B", "Zone_C"})
            problem = ReliefProblem(current_state, goal, ROAD_NETWORK)
            route, s_stats = astar(problem, h_unserved_zones)
            decision.route = route
            decision.route_cost = s_stats.solution_cost
            self._trace(decision,
                f"[A*] Route cost={s_stats.solution_cost:.1f}  expansions={s_stats.expansions}")
            if route is None:
                decision.warnings.append("A*: No feasible route found!")

        # ── LAYER 5: Game-Theoretic Allocation ────────────────────────
        if self.config.use_game_theory:
            mm_stats = MinimaxStats()
            val, act = alpha_beta(
                self.game, game_state, -math.inf, math.inf, mm_stats,
                depth_limit=self.config.search_depth
            )
            decision.allocation_action = act
            self._trace(decision,
                f"[AlphaBeta] Action={act}  value={val:.2f}  "
                f"nodes={mm_stats.nodes_visited}  prunings={mm_stats.prunings}")

        # ── Performance logging ───────────────────────────────────────
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        _, peak_kb = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.perf_log.append({
            "elapsed_ms": round(elapsed_ms, 2),
            "peak_kb":    round(peak_kb / 1024, 2),
            "warnings":   len(decision.warnings),
        })
        self._trace(decision,
            f"[Perf] {elapsed_ms:.2f}ms  peak={peak_kb/1024:.1f}KB")

        return decision


# ===========================================================================
# 3. PERFORMANCE ENGINEERING
# ===========================================================================
def performance_report(perf_log: List[Dict]) -> None:
    print("\n=== Performance Engineering Report ===")
    if not perf_log:
        print("  No cycles recorded.")
        return
    times = [e["elapsed_ms"] for e in perf_log]
    mems  = [e["peak_kb"]    for e in perf_log]
    print(f"  Cycles    : {len(times)}")
    print(f"  Avg time  : {sum(times)/len(times):.2f} ms")
    print(f"  Max time  : {max(times):.2f} ms")
    print(f"  Avg memory: {sum(mems)/len(mems):.2f} KB")
    print(f"  Peak mem  : {max(mems):.2f} KB")
    if max(times) > 500:
        print("  ⚠ Real-time deadline (500ms) breached — reduce search depth")


# ===========================================================================
# 4. FAILURE ANALYSIS
# ===========================================================================
def failure_analysis() -> None:
    print("\n=== Failure Analysis ===")
    scenarios = [
        ("Inadmissible heuristic", "A* may return sub-optimal route", "SEARCH"),
        ("Sensor bias",            "Bayes posterior skewed if sensor model is wrong", "BAYES"),
        ("CSP infeasibility",      "No valid schedule if too many constraints", "CSP"),
        ("Depth too shallow",      "Alpha-Beta misses long-term strategy",     "GAME"),
        ("HMM model drift",        "Zone status beliefs diverge over time",     "HMM"),
    ]
    print(f"  {'Failure':<30} {'Impact':<45} {'Module'}")
    print("  " + "─" * 85)
    for fail, impact, module in scenarios:
        print(f"  {fail:<30} {impact:<45} {module}")


# ===========================================================================
# 5. ETHICS & LIMITATIONS
# ===========================================================================
def ethics_and_limitations() -> None:
    print("\n=== Ethics & Limitations ===")
    topics = [
        (
            "Heuristic Bias",
            "h(n) based on zone labels may disadvantage demographically\n"
            "    marginalised zones if data under-represents them.",
        ),
        (
            "Uncertainty Miscalibration",
            "CPTs built on historical disaster data may not reflect\n"
            "    novel disaster patterns (climate change, new pathogens).",
        ),
        (
            "Adversarial Framing",
            "Treating budget authorities as MIN agents is a simplification;\n"
            "    real coordination requires collaboration, not competition.",
        ),
        (
            "Fairness in Scheduling",
            "CSP with priority constraints may systematically deprioritise\n"
            "    zones lacking political representation.",
        ),
        (
            "Explainability Obligation",
            "In life-critical deployments, every AI decision must be\n"
            "    explainable to human coordinators before execution.",
        ),
    ]
    for title, detail in topics:
        print(f"\n  [{title}]")
        print(f"    {detail}")


# ===========================================================================
# 6. ML / DL / NLP READINESS BRIDGE
# ===========================================================================
def ml_readiness_bridge() -> None:
    print("\n=== Readiness Bridge: Toward ML/DL/NLP/GenAI ===")
    mappings = [
        ("BFS/A* search",         "→ Beam search in sequence models (NLP)"),
        ("Bayesian Network",      "→ Probabilistic graphical models, VAEs"),
        ("HMM forward algorithm", "→ RNN / LSTM hidden state updates"),
        ("CSP backtracking",      "→ Constraint-guided decoding in LLMs"),
        ("Alpha-Beta / Minimax",  "→ RLHF reward modelling, MCTS in AlphaZero"),
        ("Expected utility",      "→ Policy gradient / Q-learning in RL"),
        ("Evaluation function",   "→ Neural value network (DQN, AlphaGo)"),
        ("Variable Elimination",  "→ Attention mechanism (marginalisation over tokens)"),
    ]
    print(f"  {'Foundation (This Course)':<35} {'Advanced Analogue'}")
    print("  " + "─" * 70)
    for found, adv in mappings:
        print(f"  {found:<35} {adv}")


# ===========================================================================
# 7. UNIT TESTS
# ===========================================================================
class TestCO6(unittest.TestCase):

    def setUp(self) -> None:
        self.config = HybridAgentConfig(trace=False)
        self.agent = DisasterReliefHybridAgent(self.config)
        self.state = ReliefState("Warehouse", frozenset(), 50)
        self.game_state = AllocationState(0, 100, 0, True)

    def test_reason_returns_decision(self) -> None:
        dec = self.agent.reason(
            self.state, True, True, ["Alert", "Alert"], self.game_state
        )
        self.assertIsInstance(dec, AgentDecision)

    def test_route_found(self) -> None:
        dec = self.agent.reason(
            self.state, False, False, ["Normal"], self.game_state
        )
        self.assertIsNotNone(dec.route)

    def test_schedule_found(self) -> None:
        dec = self.agent.reason(
            self.state, False, False, ["Normal"], self.game_state
        )
        self.assertIsNotNone(dec.schedule)

    def test_belief_in_range(self) -> None:
        dec = self.agent.reason(
            self.state, True, True, ["Alert"], self.game_state
        )
        self.assertGreaterEqual(dec.belief_critical, 0.0)
        self.assertLessEqual(dec.belief_critical, 1.0)

    def test_road_blocked_prob_in_range(self) -> None:
        dec = self.agent.reason(
            self.state, True, True, ["Alert"], self.game_state
        )
        self.assertGreaterEqual(dec.road_blocked_prob, 0.0)
        self.assertLessEqual(dec.road_blocked_prob, 1.0)

    def test_allocation_action_not_none(self) -> None:
        dec = self.agent.reason(
            self.state, False, False, ["Normal"], self.game_state
        )
        self.assertIsNotNone(dec.allocation_action)

    def test_perf_log_populated(self) -> None:
        self.agent.reason(
            self.state, False, False, ["Normal"], self.game_state
        )
        self.assertEqual(len(self.agent.perf_log), 1)

    def test_high_damage_triggers_warning(self) -> None:
        dec = self.agent.reason(
            self.state, True, True, ["Alert", "Alert", "Alert"], self.game_state
        )
        warning_msgs = " ".join(dec.warnings)
        self.assertIn("damage probability", warning_msgs.lower())

    def test_disabled_layers(self) -> None:
        cfg = HybridAgentConfig(
            use_rules=False, use_bayes=False, use_csp=False,
            use_search=False, use_game_theory=False, trace=False
        )
        agent = DisasterReliefHybridAgent(cfg)
        dec = agent.reason(self.state, False, False, [], self.game_state)
        # Nothing should be populated
        self.assertIsNone(dec.rule_action)
        self.assertIsNone(dec.route)
        self.assertIsNone(dec.schedule)


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  CO6 — Disaster Relief Planner: Integrated Hybrid AI")
    print("=" * 60)

    config = HybridAgentConfig(
        use_rules=True, use_bayes=True, use_csp=True,
        use_search=True, use_game_theory=True,
        search_depth=5, trace=True,
    )
    agent = DisasterReliefHybridAgent(config)

    # Simulate 3 reasoning cycles with different sensor inputs
    scenarios = [
        (
            ReliefState("Warehouse", frozenset(), 50),
            True,  True,  ["Alert", "Alert", "Normal"],
            AllocationState(0, 100, 0, True),
            "Initial dispatch — bad weather, positive sensor",
        ),
        (
            ReliefState("Zone_A", frozenset({"Zone_A"}), 40),
            False, False, ["Normal", "Normal"],
            AllocationState(1, 70, 1, False),
            "Mid-mission — good weather, Zone_A served",
        ),
        (
            ReliefState("Zone_B", frozenset({"Zone_A", "Zone_B"}), 20),
            True, False,  ["Alert", "Normal", "Alert"],
            AllocationState(2, 50, 2, True),
            "Late mission — sensor alert, low supplies",
        ),
    ]

    random.seed(0)
    for i, (state, sensor, weather, hmm_obs, game_st, label) in enumerate(scenarios):
        print(f"\n{'═'*60}")
        print(f"  Cycle {i+1}: {label}")
        print(f"{'═'*60}")
        dec = agent.reason(state, sensor, weather, hmm_obs, game_st)
        dec.display()

    # Performance
    performance_report(agent.perf_log)

    # Failure analysis
    failure_analysis()

    # Ethics
    ethics_and_limitations()

    # ML bridge
    ml_readiness_bridge()

    # Unit tests
    print("\n=== Running Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCO6)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == "__main__":
    main()
