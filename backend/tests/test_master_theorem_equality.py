"""Regression tests: the Master Theorem equality case keeps its log factor (issue #183).

``RecurrenceSolver._solve_divide_and_conquer()`` handled the equality case
``p == d`` by returning ``Θ(n log n)`` only when ``p == 1``, and a bare
``Θ(n^p)`` otherwise. For ``T(n) = 4T(n/2) + Θ(n²)`` that reported ``Θ(n²)``
with HIGH confidence, dropping the logarithmic factor Master Theorem case 2
requires.

Case 2 is stated for ``f(n) = Θ(n^d log^k n)`` with ``k >= 0`` and gives
``Θ(n^d log^(k+1) n)``, so the fix adds one logarithmic factor at every
degree rather than special-casing ``p == 1``.

The tests work directly on ``RecurrenceRelation`` so each Master Theorem case
is exercised at known ``(a, c, f)`` without depending on what the detector
extracts from source, and separately end to end on the issue's snippet to
confirm the detector does reach this branch.
"""

import textwrap

import pytest

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.complexity_classes import ComplexityClass
from app.analyzers.recurrence_solver import RecurrenceRelation, RecurrenceSolver


@pytest.fixture
def analyzer():
    return ComplexityAnalyzer()


@pytest.fixture
def parser():
    return SafeASTParser()


def _solve(a: int, c: float, local_work: ComplexityClass) -> RecurrenceRelation:
    """Solve T(n) = a T(n / c) + local_work without going through the detector."""
    rel = RecurrenceRelation(
        func_name="recurse",
        branching_factor=a,
        total_call_sites=a,
        reduction_type="divide_and_conquer",
        step_size=float(c),
        local_work=local_work,
    )
    return RecurrenceSolver.solve(rel)


# ------------------------------------------------------------------------------
# Case 2: p == d, at every degree
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, degree, expected", [
    # p = log_c(a) = d, so each level costs the same and one log factor is added.
    (2, 2, 1.0, "Θ(n log n)"),     # T(n) = 2T(n/2) + n   -> merge sort
    (4, 2, 2.0, "Θ(n² log n)"),    # T(n) = 4T(n/2) + n²  -> the issue's recurrence
    (8, 2, 3.0, "Θ(n³ log n)"),    # T(n) = 8T(n/2) + n³
    (9, 3, 2.0, "Θ(n² log n)"),    # T(n) = 9T(n/3) + n²  -> a different divisor
    (3, 3, 1.0, "Θ(n log n)"),     # T(n) = 3T(n/3) + n
    (27, 3, 3.0, "Θ(n³ log n)"),   # T(n) = 27T(n/3) + n³
])
def test_equality_case_adds_one_logarithmic_factor(a, c, degree, expected):
    """p == d gives Θ(n^d log n) at degree 1, 2 and 3 alike."""
    rel = _solve(a, c, ComplexityClass.polynomial(degree))
    assert rel.solved_complexity.tight_bound == expected
    assert rel.solved_complexity.poly_degree == degree
    assert rel.solved_complexity.log_degree == 1.0
    assert rel.is_solved is True


@pytest.mark.parametrize("a, c, degree", [(2, 2, 1.0), (4, 2, 2.0), (8, 2, 3.0)])
def test_equality_case_traversal_matches_solved(a, c, degree):
    """The traversal complexity carries the same bound as the solution."""
    rel = _solve(a, c, ComplexityClass.polynomial(degree))
    assert rel.traversal_complexity.tight_bound == rel.solved_complexity.tight_bound


@pytest.mark.parametrize("a, c, degree", [(4, 2, 2.0), (8, 2, 3.0), (9, 3, 2.0)])
def test_equality_case_is_strictly_above_the_plain_polynomial(a, c, degree):
    """The added factor is a real increase, not only a different rendering."""
    rel = _solve(a, c, ComplexityClass.polynomial(degree))
    assert rel.solved_complexity.rank_score() > ComplexityClass.polynomial(degree).rank_score()


def test_equality_case_with_polylogarithmic_work_raises_the_log_degree():
    """f(n) = Θ(n log n) at p = 1 gives Θ(n log² n), not Θ(n log n)."""
    rel = _solve(2, 2, ComplexityClass.linearithmic())
    assert rel.solved_complexity.poly_degree == 1.0
    assert rel.solved_complexity.log_degree == 2.0
    assert rel.solved_complexity.tight_bound == "Θ(n log^2 n)"


def test_equality_case_at_degree_zero_is_logarithmic():
    """a = 1 with f(n) = Θ(log n) gives Θ(log² n)."""
    rel = _solve(1, 2, ComplexityClass.logarithmic())
    assert rel.solved_complexity.poly_degree == 0.0
    assert rel.solved_complexity.log_degree == 2.0
    assert rel.solved_complexity.tight_bound == "Θ(log^2 n)"


def test_equality_case_derivation_states_the_reasoning():
    """The derivation names case 2 and the factor it contributes."""
    rel = _solve(4, 2, ComplexityClass.polynomial(2.0))
    derivation = " ".join(rel.derivation_steps)
    assert "Case 2" in derivation
    assert "logarithmic factor" in derivation
    assert "T(n) = 4T(n / 2) + Θ(n²)" in derivation
    assert "Θ(n² log n)" in derivation
    assert rel.confidence == "HIGH"


# ------------------------------------------------------------------------------
# Case 1: p > d -- unchanged, the leaves dominate and add no log factor
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, work, expected", [
    (4, 2, ComplexityClass.linear(), "Θ(n²)"),          # p = 2 > d = 1
    (8, 2, ComplexityClass.linear(), "Θ(n³)"),          # p = 3 > d = 1
    (8, 2, ComplexityClass.polynomial(2.0), "Θ(n³)"),   # p = 3 > d = 2
    (9, 3, ComplexityClass.linear(), "Θ(n²)"),          # p = 2 > d = 1
])
def test_greater_than_case_has_no_logarithmic_factor(a, c, work, expected):
    """Case 1 is Θ(n^p); a log factor here would be wrong."""
    rel = _solve(a, c, work)
    assert rel.solved_complexity.tight_bound == expected
    assert rel.solved_complexity.log_degree == 0.0
    assert rel.is_solved is True


def test_greater_than_case_derivation_names_case_one():
    rel = _solve(8, 2, ComplexityClass.polynomial(2.0))
    derivation = " ".join(rel.derivation_steps)
    assert "Case 1" in derivation
    assert "leaves dominate" in derivation


# ------------------------------------------------------------------------------
# Case 3: p < d -- the root work dominates, so T(n) = Θ(f(n))
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, work, expected", [
    (2, 2, ComplexityClass.polynomial(2.0), "Θ(n²)"),    # p = 1 < d = 2
    (2, 2, ComplexityClass.polynomial(3.0), "Θ(n³)"),    # p = 1 < d = 3
    (2, 4, ComplexityClass.polynomial(2.0), "Θ(n²)"),    # p = 0.5 < d = 2
    (3, 2, ComplexityClass.polynomial(3.0), "Θ(n³)"),    # p = 1.58 < d = 3
])
def test_less_than_case_returns_the_local_work(a, c, work, expected):
    rel = _solve(a, c, work)
    assert rel.solved_complexity.tight_bound == expected
    assert rel.is_solved is True


def test_less_than_case_keeps_the_local_work_log_factor():
    """T(n) = 2T(n/4) + n log n is Θ(n log n), not Θ(n)."""
    rel = _solve(2, 4, ComplexityClass.linearithmic())
    assert rel.solved_complexity.tight_bound == "Θ(n log n)"
    assert rel.solved_complexity.log_degree == 1.0


def test_less_than_case_derivation_states_regularity():
    """Case 3 needs the regularity condition, so the derivation says why it holds."""
    rel = _solve(2, 2, ComplexityClass.polynomial(2.0))
    derivation = " ".join(rel.derivation_steps)
    assert "Case 3" in derivation
    assert "Regularity" in derivation


# ------------------------------------------------------------------------------
# Applicability: the theorem is stated for f(n) = n^d log^k n
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("work", [
    ComplexityClass.exponential(2.0),
    ComplexityClass.factorial(),
    ComplexityClass.unknown("unresolved local work"),
    ComplexityClass.from_big_o("O(n^2 + m)"),
])
def test_non_polynomial_local_work_is_reported_unsolved(work):
    """No (d, k) means no case comparison, so no confident tight bound."""
    rel = _solve(3, 2, work)
    assert rel.is_solved is False
    assert rel.confidence == "LOW"
    assert rel.solved_complexity.category == "unknown"
    assert "does not determine this recurrence" in " ".join(rel.derivation_steps)
    assert "not polynomially bounded" in rel.solved_complexity.big_o


def test_polynomial_local_work_is_still_solved():
    """The guard does not catch the shapes the theorem does cover."""
    for work in (
        ComplexityClass.constant(),
        ComplexityClass.logarithmic(),
        ComplexityClass.linear(),
        ComplexityClass.linearithmic(),
        ComplexityClass.polynomial(2.0),
    ):
        assert _solve(3, 2, work).is_solved is True


# ------------------------------------------------------------------------------
# Specialised branches above the general one keep their published bounds
# ------------------------------------------------------------------------------

@pytest.mark.parametrize("a, c, work, expected", [
    (1, 2, ComplexityClass.constant(), "Θ(log n)"),   # binary search
    (2, 2, ComplexityClass.constant(), "Θ(n)"),       # halving traversal
    (2, 2, ComplexityClass.linear(), "Θ(n log n)"),   # merge sort
    (4, 2, ComplexityClass.constant(), "Θ(n²)"),      # 4T(n/2) + 1
    (4, 2, ComplexityClass.linear(), "Θ(n²)"),        # 4T(n/2) + n
])
def test_specialised_recurrences_are_unchanged(a, c, work, expected):
    assert _solve(a, c, work).solved_complexity.tight_bound == expected


# ------------------------------------------------------------------------------
# End to end: the detector reaches this branch for the issue's snippet
# ------------------------------------------------------------------------------

ISSUE_SNIPPET = """
def recurse(n):
    if n <= 1:
        return 1
    total = 0
    for i in range(n):
        for j in range(n):
            total += i + j
    return (
        recurse(n // 2)
        + recurse(n // 2)
        + recurse(n // 2)
        + recurse(n // 2)
        + total
    )
"""


def _analyze(analyzer, parser, source):
    tree, err = parser.parse_code(textwrap.dedent(source))
    assert err is None, err
    return analyzer.analyze(tree)


def test_issue_snippet_extracts_the_expected_recurrence(analyzer, parser):
    """The detector must recognise 4 calls at n // 2 with quadratic local work."""
    recurrence = _analyze(analyzer, parser, ISSUE_SNIPPET).recurrence
    assert recurrence.present is True
    assert recurrence.branching_factor == 4
    assert recurrence.expression == "T(n) = 4T(n / 2) + Θ(n²)"
    assert recurrence.is_solved is True


def test_issue_snippet_reports_the_logarithmic_factor(analyzer, parser):
    """The reported bound is Θ(n² log n), not Θ(n²)."""
    result = _analyze(analyzer, parser, ISSUE_SNIPPET)
    scope = next(fa for fa in result.function_analyses if fa["name"] == "recurse")
    assert scope["time_complexity"] == "O(n² log n)"
    assert result.time_complexity == "O(n² log n)"
    assert result.analysis_status == "COMPLETE"
    assert result.confidence == "HIGH"


def test_issue_snippet_derivation_is_visible_to_the_caller(analyzer, parser):
    """The equality-case reasoning reaches the response, not only the solver."""
    derivation = " ".join(_analyze(analyzer, parser, ISSUE_SNIPPET).recurrence.derivation_steps)
    assert "Case 2" in derivation
    assert "Θ(n² log n)" in derivation


def test_merge_sort_shape_is_unchanged_end_to_end(analyzer, parser):
    """A control the fix must not move: 2T(n/2) + n stays Θ(n log n)."""
    result = _analyze(analyzer, parser, """
        def merge_sort(arr):
            if len(arr) <= 1:
                return arr
            mid = len(arr) // 2
            left = merge_sort(arr[:mid])
            right = merge_sort(arr[mid:])
            merged = []
            for item in left:
                merged.append(item)
            return merged
    """)
    scope = next(fa for fa in result.function_analyses if fa["name"] == "merge_sort")
    assert scope["time_complexity"] == "O(n log n)"


def test_analyze_endpoint_reports_the_logarithmic_factor():
    """The corrected bound is what the API returns."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        response = client.post(
            "/api/analyze",
            json={"title": "Issue 183 Master Theorem equality", "code": ISSUE_SNIPPET},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["time_complexity"] == "O(n² log n)"
    assert payload["confidence"] == "HIGH"
    scope = next(fa for fa in payload["function_analyses"] if fa["name"] == "recurse")
    assert scope["time_complexity"] == "O(n² log n)"
