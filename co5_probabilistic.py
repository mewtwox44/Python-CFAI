"""
=============================================================================
CO5 — Probabilistic Reasoning & Uncertainty
Project: Disaster Relief Resource Planner
=============================================================================
Covers:
  • Probability review (as needed)
  • Bayes' Rule
  • Bayesian Networks (structure, CPT)
  • Inference by Variable Elimination (worked example)
  • Belief Propagation intuition
  • Sampling inference: Rejection Sampling & Likelihood Weighting (concept)
  • Markov Chains & HMM intuition for zone-status tracking
  • Sensor Fusion reasoning case
  • Uncertainty-aware decisions (Expected Utility concept)
=============================================================================
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ===========================================================================
# 1. PROBABILITY BASICS & BAYES' RULE
# ===========================================================================
class BayesRule:
    """
    Scenario: Given a damage-assessment sensor reading, what is the
    probability that a zone is critically damaged?

    Variables:
      D = zone is Damaged (True/False)
      S = Sensor reports Damaged (True/False)

    P(D=T)           = 0.3   (prior: 30% of zones severely damaged post-disaster)
    P(S=T | D=T)     = 0.9   (sensor sensitivity)
    P(S=T | D=F)     = 0.1   (false positive rate)
    """

    prior_damaged: float = 0.3
    p_sensor_pos_given_damaged: float = 0.9
    p_sensor_pos_given_ok: float = 0.1

    def posterior(self, sensor_positive: bool) -> Dict[str, float]:
        """
        Compute P(D | S) using Bayes' Rule.
        P(D=T|S=T) = P(S=T|D=T) * P(D=T) / P(S=T)
        """
        p_d = self.prior_damaged
        p_not_d = 1.0 - p_d

        if sensor_positive:
            p_s = (self.p_sensor_pos_given_damaged * p_d
                   + self.p_sensor_pos_given_ok * p_not_d)
            p_d_given_s = (self.p_sensor_pos_given_damaged * p_d) / p_s
        else:
            p_s_neg = ((1 - self.p_sensor_pos_given_damaged) * p_d
                       + (1 - self.p_sensor_pos_given_ok) * p_not_d)
            p_d_given_s = ((1 - self.p_sensor_pos_given_damaged) * p_d) / p_s_neg

        return {
            "P(Damaged | Sensor)":    round(p_d_given_s, 4),
            "P(OK       | Sensor)":   round(1 - p_d_given_s, 4),
        }

    def display(self) -> None:
        print("\n=== Bayes' Rule: Damage Assessment ===")
        for reading, label in [(True, "Sensor=POSITIVE"), (False, "Sensor=NEGATIVE")]:
            post = self.posterior(reading)
            print(f"\n  {label}:")
            for k, v in post.items():
                print(f"    {k} = {v}")


# ===========================================================================
# 2. BAYESIAN NETWORK
# ===========================================================================
@dataclass
class BayesianNetwork:
    """
    Simple Bayesian Network for the Disaster Relief domain.

    Graph (directed):
      Weather → Road_Blocked
      Damage  → Road_Blocked
      Road_Blocked → Delivery_Delayed

    Each node has a Conditional Probability Table (CPT).
    All variables are binary: True / False.
    """

    # Prior CPTs (unconditional)
    cpt_weather: Dict[bool, float] = field(default_factory=lambda: {
        True: 0.4,   # P(Weather=BadWeather) = 0.4
        False: 0.6,
    })
    cpt_damage: Dict[bool, float] = field(default_factory=lambda: {
        True: 0.3,
        False: 0.7,
    })

    # P(Road_Blocked | Weather, Damage)
    cpt_road: Dict[Tuple[bool, bool], Dict[bool, float]] = field(
        default_factory=lambda: {
            (True, True):   {True: 0.95, False: 0.05},
            (True, False):  {True: 0.70, False: 0.30},
            (False, True):  {True: 0.80, False: 0.20},
            (False, False): {True: 0.10, False: 0.90},
        }
    )

    # P(Delivery_Delayed | Road_Blocked)
    cpt_delayed: Dict[bool, Dict[bool, float]] = field(
        default_factory=lambda: {
            True:  {True: 0.90, False: 0.10},
            False: {True: 0.20, False: 0.80},
        }
    )

    def p_road_blocked(self, weather: bool, damage: bool) -> float:
        return self.cpt_road[(weather, damage)][True]

    def p_delayed(self, road_blocked: bool) -> float:
        return self.cpt_delayed[road_blocked][True]

    def p_joint(
        self,
        weather: bool,
        damage: bool,
        road: bool,
        delayed: bool,
    ) -> float:
        """Full joint probability P(W, D, R, Del)."""
        p_w  = self.cpt_weather[weather]
        p_d  = self.cpt_damage[damage]
        p_r  = self.cpt_road[(weather, damage)][road]
        p_del = self.cpt_delayed[road][delayed]
        return p_w * p_d * p_r * p_del

    def display_structure(self) -> None:
        print("\n=== Bayesian Network Structure ===")
        print("  Weather ──┐")
        print("            ├──► Road_Blocked ──► Delivery_Delayed")
        print("  Damage  ──┘")
        print()
        print("  CPT: Road_Blocked | Weather  Damage")
        for (w, d), dist in self.cpt_road.items():
            print(f"    W={int(w)} D={int(d)} → P(Blocked)={dist[True]}")


# ===========================================================================
# 3. VARIABLE ELIMINATION (worked example)
# ===========================================================================
def variable_elimination_demo(bn: BayesianNetwork) -> None:
    """
    Query: P(Delivery_Delayed = True | Weather = True)
    Eliminate variables: Damage, Road_Blocked
    """
    print("\n=== Variable Elimination ===")
    print("  Query: P(Delayed=T | Weather=T)")
    print("  Eliminating: Damage, Road_Blocked\n")

    weather = True

    # Step 1: Sum out Damage
    # f1(road) = Σ_d P(road|weather,d) * P(d)
    f1: Dict[bool, float] = {}
    for road in [True, False]:
        val = sum(
            bn.cpt_road[(weather, d)][road] * bn.cpt_damage[d]
            for d in [True, False]
        )
        f1[road] = val
        print(f"  f1(Road={road}) = {val:.4f}  ← marginalised over Damage")

    # Step 2: Sum out Road_Blocked
    # f2(delayed) = Σ_road P(delayed|road) * f1(road)
    f2: Dict[bool, float] = {}
    for delayed in [True, False]:
        val = sum(
            bn.cpt_delayed[road][delayed] * f1[road]
            for road in [True, False]
        )
        f2[delayed] = val

    # Step 3: Normalise
    total = sum(f2.values())
    result = {k: v / total for k, v in f2.items()}
    print(f"\n  P(Delayed=T | Weather=T) = {result[True]:.4f}")
    print(f"  P(Delayed=F | Weather=T) = {result[False]:.4f}")


# ===========================================================================
# 4. BELIEF PROPAGATION INTUITION
# ===========================================================================
def belief_propagation_intuition() -> None:
    print("\n=== Belief Propagation Intuition ===")
    print(
        "  In a tree-structured BN, messages flow up (evidence→root)\n"
        "  and down (prior→leaves).\n"
        "  Each node receives λ-messages from children and π-messages\n"
        "  from parents, multiplies them, and passes marginal beliefs on.\n"
        "  For the disaster planner:\n"
        "    • GPS evidence propagates up to Road_Blocked belief.\n"
        "    • Weather prior propagates down to update Delivery_Delayed.\n"
        "  Loopy belief propagation extends this to graphs with cycles\n"
        "  (approximate but often converges in practice)."
    )


# ===========================================================================
# 5. SAMPLING INFERENCE
# ===========================================================================
def rejection_sampling(
    bn: BayesianNetwork,
    n_samples: int = 10_000,
    query_weather: bool = True,
) -> float:
    """
    P(Delayed=True | Weather=query_weather) via rejection sampling.
    Sample from joint, reject samples inconsistent with evidence.
    """
    accepted = 0
    delayed_true = 0
    rng = random.Random(42)

    for _ in range(n_samples):
        # Sample each variable from its CPT
        w = rng.random() < bn.cpt_weather[True]
        d = rng.random() < bn.cpt_damage[True]
        r = rng.random() < bn.cpt_road[(w, d)][True]
        delay = rng.random() < bn.cpt_delayed[r][True]

        if w == query_weather:   # consistent with evidence
            accepted += 1
            if delay:
                delayed_true += 1

    if accepted == 0:
        return float("nan")
    return delayed_true / accepted


def likelihood_weighting_concept() -> None:
    print("\n=== Likelihood Weighting Concept ===")
    print(
        "  Unlike rejection sampling, LW fixes evidence variables and\n"
        "  weights each sample by the probability of the evidence.\n"
        "  Weight w = Π P(evidence_var | parents).\n"
        "  More efficient than rejection sampling for rare evidence.\n"
        "  In the disaster planner: when road conditions are rarely blocked,\n"
        "  LW gives better estimates than discarding most samples."
    )


# ===========================================================================
# 6. MARKOV CHAINS & HMM INTUITION
# ===========================================================================
@dataclass
class HMMZoneTracker:
    """
    Hidden Markov Model for tracking zone-damage status over time.
    Hidden state  X_t ∈ {OK, CRITICAL}
    Observation   O_t ∈ {Normal, Alert}

    Transition model P(X_t | X_{t-1}):
      OK→OK: 0.8, OK→CRITICAL: 0.2
      CRITICAL→OK: 0.1, CRITICAL→CRITICAL: 0.9

    Sensor model P(O_t | X_t):
      OK → Normal: 0.9, Alert: 0.1
      CRITICAL → Normal: 0.2, Alert: 0.8
    """
    trans: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "OK":       {"OK": 0.8, "CRITICAL": 0.2},
        "CRITICAL": {"OK": 0.1, "CRITICAL": 0.9},
    })
    sensor: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "OK":       {"Normal": 0.9, "Alert": 0.1},
        "CRITICAL": {"Normal": 0.2, "Alert": 0.8},
    })
    states: List[str] = field(default_factory=lambda: ["OK", "CRITICAL"])

    def forward(
        self,
        observations: List[str],
        prior: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, float]]:
        """
        Forward algorithm: compute P(X_t | o_{1:t}) for each time step.
        """
        if prior is None:
            prior = {"OK": 0.7, "CRITICAL": 0.3}

        belief = dict(prior)
        history = [dict(belief)]

        for obs in observations:
            new_belief: Dict[str, float] = {}
            for s in self.states:
                predict = sum(
                    belief[prev_s] * self.trans[prev_s][s]
                    for prev_s in self.states
                )
                new_belief[s] = self.sensor[s][obs] * predict

            # Normalise
            total = sum(new_belief.values())
            belief = {s: v / total for s, v in new_belief.items()}
            history.append(dict(belief))

        return history

    def display_tracking(self, observations: List[str]) -> None:
        print("\n=== HMM Zone Status Tracking ===")
        print(f"  Observations: {observations}")
        history = self.forward(observations)
        for t, belief in enumerate(history):
            label = "Prior" if t == 0 else f"t={t} obs={observations[t-1]}"
            ok_pct = belief.get("OK", 0) * 100
            crit_pct = belief.get("CRITICAL", 0) * 100
            print(f"  {label:<20}: OK={ok_pct:5.1f}%  CRITICAL={crit_pct:5.1f}%")


# ===========================================================================
# 7. SENSOR FUSION
# ===========================================================================
def sensor_fusion_demo() -> None:
    """
    Fuse two independent sensors to estimate road-blocked probability.
    GPS sensor: P(blocked | GPS_alert) = 0.7
    Drone sensor: P(blocked | Drone_alert) = 0.8
    If both alert, fuse using naive Bayes assumption.
    """
    print("\n=== Sensor Fusion ===")
    p_prior = 0.3    # prior P(blocked)

    def update(prior: float, likelihood_pos: float, likelihood_neg: float) -> float:
        numerator = likelihood_pos * prior
        evidence = likelihood_pos * prior + likelihood_neg * (1 - prior)
        return numerator / evidence

    # After GPS alert
    p_after_gps = update(p_prior, 0.7, 0.15)
    print(f"  After GPS alert    : P(blocked) = {p_after_gps:.4f}")

    # After Drone alert (update from GPS posterior)
    p_after_drone = update(p_after_gps, 0.8, 0.1)
    print(f"  After Drone alert  : P(blocked) = {p_after_drone:.4f}")
    print(f"  → Fused estimate:   P(blocked) = {p_after_drone:.4f}")
    print("  (Both sensors agree → high confidence route is blocked)")


# ===========================================================================
# 8. EXPECTED UTILITY DECISION
# ===========================================================================
def expected_utility_decision() -> None:
    """
    Choose between two routes based on expected utility.
    Route A: P(blocked)=0.2, travel_time=30min, detour_cost=60min
    Route B: P(blocked)=0.6, travel_time=20min, detour_cost=80min
    Utility = -(expected travel time), higher is better.
    """
    print("\n=== Expected Utility Decision ===")

    def eu(p_blocked: float, normal_time: float, blocked_time: float) -> float:
        return -(p_blocked * blocked_time + (1 - p_blocked) * normal_time)

    eu_a = eu(0.2, 30, 60)
    eu_b = eu(0.6, 20, 80)

    print(f"  Route A: EU = {eu_a:.2f}  (EU = -(0.2×60 + 0.8×30))")
    print(f"  Route B: EU = {eu_b:.2f}  (EU = -(0.6×80 + 0.4×20))")
    choice = "Route A" if eu_a > eu_b else "Route B"
    print(f"  → Optimal choice: {choice}")


# ===========================================================================
# 9. UNIT TESTS
# ===========================================================================
class TestCO5(unittest.TestCase):

    def setUp(self) -> None:
        self.bn = BayesianNetwork()
        self.bayes = BayesRule()
        self.hmm = HMMZoneTracker()

    def test_bayes_posterior_sums_to_one(self) -> None:
        post = self.bayes.posterior(True)
        total = sum(post.values())
        self.assertAlmostEqual(total, 1.0, places=5)

    def test_bayes_positive_raises_posterior(self) -> None:
        post_pos = self.bayes.posterior(True)["P(Damaged | Sensor)"]
        post_neg = self.bayes.posterior(False)["P(Damaged | Sensor)"]
        self.assertGreater(post_pos, post_neg)

    def test_joint_probability_positive(self) -> None:
        p = self.bn.p_joint(True, True, True, True)
        self.assertGreater(p, 0)

    def test_joint_sums_to_one(self) -> None:
        total = sum(
            self.bn.p_joint(w, d, r, del_)
            for w in [True, False]
            for d in [True, False]
            for r in [True, False]
            for del_ in [True, False]
        )
        self.assertAlmostEqual(total, 1.0, places=5)

    def test_hmm_forward_normalised(self) -> None:
        history = self.hmm.forward(["Alert", "Alert", "Normal"])
        for belief in history:
            self.assertAlmostEqual(sum(belief.values()), 1.0, places=5)

    def test_hmm_alert_increases_critical(self) -> None:
        prior = {"OK": 0.7, "CRITICAL": 0.3}
        history = self.hmm.forward(["Alert"], prior=prior)
        self.assertGreater(history[-1]["CRITICAL"], prior["CRITICAL"])

    def test_rejection_sampling_approx(self) -> None:
        p = rejection_sampling(self.bn, n_samples=5000, query_weather=True)
        # Should be somewhere between 0.3 and 0.8 for delayed given bad weather
        self.assertGreater(p, 0.2)
        self.assertLess(p, 0.95)

    def test_variable_elimination_runs(self) -> None:
        # Just ensure no exception
        variable_elimination_demo(self.bn)


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  CO5 — Disaster Relief Planner: Probabilistic Reasoning")
    print("=" * 60)

    bn = BayesianNetwork()

    # Bayes' Rule
    BayesRule().display()

    # Bayesian Network
    bn.display_structure()

    # Variable Elimination
    variable_elimination_demo(bn)

    # Belief Propagation
    belief_propagation_intuition()

    # Sampling
    print("\n=== Rejection Sampling ===")
    p_bad = rejection_sampling(bn, n_samples=20_000, query_weather=True)
    p_good = rejection_sampling(bn, n_samples=20_000, query_weather=False)
    print(f"  P(Delayed | BadWeather)  ≈ {p_bad:.4f}  (rejection sampling, 20k)")
    print(f"  P(Delayed | GoodWeather) ≈ {p_good:.4f}  (rejection sampling, 20k)")

    likelihood_weighting_concept()

    # HMM
    observations = ["Normal", "Alert", "Alert", "Normal", "Alert"]
    HMMZoneTracker().display_tracking(observations)

    # Sensor fusion
    sensor_fusion_demo()

    # Expected utility
    expected_utility_decision()

    # Unit tests
    print("\n=== Running Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCO5)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == "__main__":
    main()
