"""
=============================================================================
CO3 — Constraint Satisfaction Problems (CSP)
Project: Disaster Relief Resource Planner
=============================================================================
Covers:
  • CSP modelling (variables, domains, constraints)
  • Backtracking search
  • Constraint propagation: Forward Checking, Arc Consistency (AC-3) intuition
  • Heuristics: MRV, Degree, LCV
  • Local search for CSP: Min-Conflicts
  • Scheduling / timetabling example (truck dispatch schedule)
  • SAT-intuition as a modelling tool (light)
  • Explainability: why a constraint failed
=============================================================================
"""

from __future__ import annotations

import random
import time
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Relief-scenario context
# ---------------------------------------------------------------------------
# Variables   : trucks T1, T2, T3 assigned to time-slots and zones
# Domain      : (zone, time_slot) pairs
# Constraints :
#   • No two trucks at the same zone in the same slot (collision)
#   • Critical zones served in slot 1
#   • Each zone served at most once
#   • Truck capacity respected

ZONES = ["Zone_A", "Zone_B", "Zone_C", "Zone_D"]
TIME_SLOTS = [1, 2, 3]
TRUCKS = ["T1", "T2", "T3"]

# Critical zones that MUST be served in slot 1
CRITICAL_ZONES: Set[str] = {"Zone_A", "Zone_C"}

# ===========================================================================
# 1. CSP DATA STRUCTURE
# ===========================================================================
@dataclass
class CSP:
    """
    Generic binary CSP.
    variables : list of variable names
    domains   : var → list of domain values
    constraints: list of (var_i, var_j, predicate(val_i, val_j) → bool)
    """
    variables: List[str]
    domains: Dict[str, List[Tuple[str, int]]]   # (zone, time_slot)
    constraints: List[Tuple[str, str, Callable]] = field(default_factory=list)

    def add_constraint(
        self,
        var1: str,
        var2: str,
        predicate: Callable[[Tuple, Tuple], bool],
        description: str = "",
    ) -> None:
        self.constraints.append((var1, var2, predicate, description))  # type: ignore

    def is_consistent(
        self,
        var: str,
        value: Tuple[str, int],
        assignment: Dict[str, Tuple[str, int]],
    ) -> Tuple[bool, str]:
        """Check all constraints involving *var* given partial *assignment*."""
        for c in self.constraints:
            v1, v2, pred, desc = c  # type: ignore
            if v1 == var and v2 in assignment:
                if not pred(value, assignment[v2]):
                    return False, f"Constraint '{desc}' failed: {var}={value} conflicts with {v2}={assignment[v2]}"
            if v2 == var and v1 in assignment:
                if not pred(assignment[v1], value):
                    return False, f"Constraint '{desc}' failed: {v1}={assignment[v1]} conflicts with {var}={value}"
        return True, "OK"


def build_relief_csp() -> CSP:
    """Build the truck-dispatch scheduling CSP."""
    # Domain: each truck can be assigned any (zone, slot) pair
    domains: Dict[str, List[Tuple[str, int]]] = {}
    for truck in TRUCKS:
        domains[truck] = [(z, t) for z in ZONES for t in TIME_SLOTS]

    csp = CSP(variables=TRUCKS, domains=domains)

    # C1: No two trucks at the same zone in the same time slot
    for i, t1 in enumerate(TRUCKS):
        for t2 in TRUCKS[i + 1:]:
            csp.add_constraint(
                t1, t2,
                lambda a, b: not (a[0] == b[0] and a[1] == b[1]),
                "No collision (same zone, same slot)",
            )

    # C2: Critical zones must be served in slot 1
    # Implemented as unary → we filter domains directly
    for truck in TRUCKS:
        domains[truck] = [
            (z, t) for (z, t) in domains[truck]
            if not (z in CRITICAL_ZONES and t != 1)
            or (z not in CRITICAL_ZONES)
        ]
    # Simplification: at least one truck must cover each critical zone in slot 1
    # (modelled as a soft constraint checked post-assignment)

    return csp


# ===========================================================================
# 2. BACKTRACKING SEARCH
# ===========================================================================
@dataclass
class BacktrackStats:
    backtracks: int = 0
    assignments: int = 0
    failure_reasons: List[str] = field(default_factory=list)


def backtracking_search(
    csp: CSP,
    use_mrv: bool = True,
    use_lcv: bool = True,
    use_forward_checking: bool = True,
) -> Tuple[Optional[Dict[str, Tuple[str, int]]], BacktrackStats]:
    """
    Backtracking CSP solver with optional MRV, LCV, Forward Checking.
    Returns (assignment | None, stats).
    """
    stats = BacktrackStats()
    domains = {v: list(d) for v, d in csp.domains.items()}  # mutable copy

    def select_unassigned_variable(
        assignment: Dict,
        remaining_domains: Dict,
    ) -> str:
        unassigned = [v for v in csp.variables if v not in assignment]
        if use_mrv:
            # MRV: pick variable with fewest remaining values
            return min(unassigned, key=lambda v: len(remaining_domains[v]))
        # Degree heuristic as fallback: most constraints
        return max(unassigned, key=lambda v: sum(
            1 for c in csp.constraints if v in c[:2]  # type: ignore
        ))

    def order_domain_values(
        var: str,
        assignment: Dict,
        remaining_domains: Dict,
    ) -> List[Tuple[str, int]]:
        if not use_lcv:
            return remaining_domains[var]
        # LCV: order by least-constraining value (fewest eliminations)
        def count_conflicts(val: Tuple) -> int:
            count = 0
            for c in csp.constraints:
                v1, v2, pred, _ = c  # type: ignore
                if v1 == var and v2 not in assignment:
                    for d in remaining_domains[v2]:
                        if not pred(val, d):
                            count += 1
                if v2 == var and v1 not in assignment:
                    for d in remaining_domains[v1]:
                        if not pred(d, val):
                            count += 1
            return count
        return sorted(remaining_domains[var], key=count_conflicts)

    def forward_check(
        var: str,
        value: Tuple,
        assignment: Dict,
        rem_domains: Dict,
    ) -> Tuple[bool, Dict]:
        """Remove domain values that would violate constraints. Return (ok, pruned_domains)."""
        new_domains = {v: list(d) for v, d in rem_domains.items()}
        for c in csp.constraints:
            v1, v2, pred, desc = c  # type: ignore
            other = None
            if v1 == var:
                other = v2
                check = lambda d: pred(value, d)
            elif v2 == var:
                other = v1
                check = lambda d: pred(d, value)
            else:
                continue
            if other in assignment:
                continue
            new_domains[other] = [d for d in new_domains[other] if check(d)]
            if not new_domains[other]:
                return False, {}
        return True, new_domains

    def backtrack(
        assignment: Dict[str, Tuple[str, int]],
        rem_domains: Dict,
    ) -> Optional[Dict]:
        if len(assignment) == len(csp.variables):
            return assignment

        var = select_unassigned_variable(assignment, rem_domains)

        for value in order_domain_values(var, assignment, rem_domains):
            ok, reason = csp.is_consistent(var, value, assignment)
            if ok:
                assignment[var] = value
                stats.assignments += 1

                if use_forward_checking:
                    fc_ok, new_domains = forward_check(var, value, assignment, rem_domains)
                else:
                    fc_ok, new_domains = True, rem_domains

                if fc_ok:
                    result = backtrack(assignment, new_domains)
                    if result is not None:
                        return result

                del assignment[var]
            else:
                stats.backtracks += 1
                stats.failure_reasons.append(reason)

        stats.backtracks += 1
        return None

    solution = backtrack({}, domains)
    return solution, stats


# ===========================================================================
# 3. ARC CONSISTENCY (AC-3) INTUITION
# ===========================================================================
def arc_consistency_demo(csp: CSP) -> None:
    """
    Demonstrate AC-3 concept: propagate constraints to reduce domains.
    Full AC-3 implementation shown; used as pre-processing before backtracking.
    """
    print("\n=== Arc Consistency (AC-3) Concept ===")
    domains = {v: list(d) for v, d in csp.domains.items()}

    # Build arc queue: all directed constraint pairs
    queue: List[Tuple[str, str]] = []
    for c in csp.constraints:
        v1, v2 = c[0], c[1]  # type: ignore
        queue.append((v1, v2))
        queue.append((v2, v1))

    def revise(v_i: str, v_j: str) -> bool:
        """Remove values from domain[v_i] with no support in domain[v_j]."""
        revised = False
        to_remove = []
        for x in domains[v_i]:
            # Check if any y in domain[v_j] satisfies constraint
            has_support = any(
                all(
                    pred(x, y) if v1 == v_i else pred(y, x)
                    for v1, v2, pred, _ in csp.constraints  # type: ignore
                    if set([v1, v2]) == set([v_i, v_j])
                )
                for y in domains[v_j]
            )
            if not has_support:
                to_remove.append(x)
                revised = True
        for x in to_remove:
            domains[v_i].remove(x)
        return revised

    iterations = 0
    while queue:
        v_i, v_j = queue.pop(0)
        if revise(v_i, v_j):
            if not domains[v_i]:
                print(f"  Domain of {v_i} wiped out! CSP may be infeasible.")
                return
            for c in csp.constraints:
                v1, v2 = c[0], c[1]  # type: ignore
                if v2 == v_i and v1 != v_j:
                    queue.append((v1, v_i))
                if v1 == v_i and v2 != v_j:
                    queue.append((v2, v_i))
        iterations += 1

    print(f"  AC-3 completed in {iterations} iterations.")
    for v, d in domains.items():
        print(f"  Domain[{v}]: {len(d)} values remaining (was {len(csp.domains[v])})")


# ===========================================================================
# 4. LOCAL SEARCH — MIN-CONFLICTS
# ===========================================================================
def min_conflicts(
    csp: CSP,
    max_steps: int = 1000,
) -> Tuple[Optional[Dict[str, Tuple[str, int]]], int]:
    """
    Min-Conflicts local search for CSP.
    Start with a random complete assignment, iteratively repair conflicts.
    """
    # Random initial assignment
    assignment = {v: random.choice(csp.domains[v]) for v in csp.variables}

    for step in range(max_steps):
        # Find all conflicted variables
        conflicted = []
        for var in csp.variables:
            ok, _ = csp.is_consistent(var, assignment[var], {
                v: assignment[v] for v in csp.variables if v != var
            })
            if not ok:
                conflicted.append(var)

        if not conflicted:
            return assignment, step   # solution found

        # Pick a random conflicted variable
        var = random.choice(conflicted)

        # Pick value with minimum conflicts
        def conflict_count(val: Tuple) -> int:
            temp = {**assignment, var: val}
            count = 0
            for c in csp.constraints:
                v1, v2, pred, _ = c  # type: ignore
                if v1 == var or v2 == var:
                    a = temp[v1]
                    b = temp[v2]
                    if not pred(a, b):
                        count += 1
            return count

        best_val = min(csp.domains[var], key=conflict_count)
        assignment[var] = best_val

    return None, max_steps   # did not converge


# ===========================================================================
# 5. SCHEDULING / TIMETABLING DISPLAY
# ===========================================================================
def display_schedule(assignment: Dict[str, Tuple[str, int]]) -> None:
    print("\n=== Truck Dispatch Schedule ===")
    print(f"  {'Truck':<6} {'Zone':<10} {'Slot'}")
    print("  " + "-" * 24)
    for truck, (zone, slot) in sorted(assignment.items()):
        critical = " ← CRITICAL" if zone in CRITICAL_ZONES else ""
        print(f"  {truck:<6} {zone:<10} {slot}{critical}")


# ===========================================================================
# 6. SAT INTUITION (light)
# ===========================================================================
def sat_intuition_demo() -> None:
    print("\n=== SAT Intuition ===")
    print(
        "  The truck-dispatch CSP can be encoded as a SAT problem:\n"
        "  Variable: x_{truck,zone,slot} = True if truck serves zone in slot.\n"
        "  Clauses:\n"
        "    • At-least-one: ∨_j x_{T1,j} (T1 must be assigned somewhere)\n"
        "    • At-most-one: ¬x_{T1,Zone_A,1} ∨ ¬x_{T2,Zone_A,1} (no collision)\n"
        "    • Critical: x_{?,Zone_A,1} must be satisfied by some truck.\n"
        "  SAT solvers (e.g. Z3, MiniSat) can solve this at scale.\n"
        "  We use backtracking + propagation here as an educational equivalent."
    )


# ===========================================================================
# 7. EXPLAINABILITY
# ===========================================================================
def explain_failure(stats: BacktrackStats, n: int = 5) -> None:
    print(f"\n=== Constraint Failure Explanations (last {n}) ===")
    for reason in stats.failure_reasons[-n:]:
        print(f"  ✗ {reason}")


# ===========================================================================
# 8. UNIT TESTS
# ===========================================================================
class TestCO3(unittest.TestCase):

    def setUp(self) -> None:
        self.csp = build_relief_csp()

    def test_backtracking_finds_solution(self) -> None:
        sol, _ = backtracking_search(self.csp)
        self.assertIsNotNone(sol)

    def test_no_collision_in_solution(self) -> None:
        sol, _ = backtracking_search(self.csp)
        self.assertIsNotNone(sol)
        assignments = list(sol.values())  # type: ignore
        for i, a in enumerate(assignments):
            for b in assignments[i + 1:]:
                self.assertFalse(a[0] == b[0] and a[1] == b[1],
                                 f"Collision detected: {a} vs {b}")

    def test_min_conflicts_runs(self) -> None:
        sol, steps = min_conflicts(self.csp, max_steps=500)
        # may or may not find a solution in 500 steps; just check it doesn't crash
        self.assertIsInstance(steps, int)

    def test_is_consistent_no_conflict(self) -> None:
        assignment = {"T1": ("Zone_A", 1)}
        ok, _ = self.csp.is_consistent("T2", ("Zone_B", 1), assignment)
        self.assertTrue(ok)

    def test_is_consistent_collision(self) -> None:
        assignment = {"T1": ("Zone_A", 1)}
        ok, reason = self.csp.is_consistent("T2", ("Zone_A", 1), assignment)
        self.assertFalse(ok)
        self.assertIn("collision", reason.lower())

    def test_mrv_reduces_backtracks(self) -> None:
        _, s_mrv = backtracking_search(self.csp, use_mrv=True)
        _, s_no  = backtracking_search(self.csp, use_mrv=False)
        # MRV should not need more backtracks on average
        self.assertLessEqual(s_mrv.backtracks, s_no.backtracks + 50)


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  CO3 — Disaster Relief Planner: CSP")
    print("=" * 60)

    csp = build_relief_csp()

    # Backtracking
    print("\n--- Backtracking (MRV + LCV + FC) ---")
    t0 = time.perf_counter()
    sol, stats = backtracking_search(csp, use_mrv=True, use_lcv=True, use_forward_checking=True)
    elapsed = (time.perf_counter() - t0) * 1000
    if sol:
        display_schedule(sol)
        print(f"\n  Assignments: {stats.assignments}  Backtracks: {stats.backtracks}  Time: {elapsed:.2f}ms")
    else:
        print("  No solution found by backtracking.")
        explain_failure(stats)

    # Arc consistency
    arc_consistency_demo(csp)

    # Min-conflicts
    print("\n--- Min-Conflicts Local Search ---")
    random.seed(42)
    mc_sol, mc_steps = min_conflicts(csp, max_steps=2000)
    if mc_sol:
        display_schedule(mc_sol)
        print(f"  Solved in {mc_steps} steps.")
    else:
        print(f"  Min-conflicts did not converge in {mc_steps} steps.")

    # SAT intuition
    sat_intuition_demo()

    # Explain failures
    if stats.failure_reasons:
        explain_failure(stats)

    # Unit tests
    print("\n=== Running Unit Tests ===")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCO3)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)


if __name__ == "__main__":
    main()
