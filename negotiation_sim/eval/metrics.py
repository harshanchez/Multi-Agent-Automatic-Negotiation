from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

from negotiation_sim.core.scenario import ScenarioSpec, enumerate_outcomes


def social_welfare(utilities: Mapping[str, float]) -> float:
    return float(sum(float(u) for u in utilities.values()))


def gini_coefficient(values: Iterable[float]) -> float:
    x = np.asarray([float(v) for v in values], dtype=float)
    if x.size == 0:
        return 0.0
    x = np.clip(x, 0.0, None)
    s = float(x.sum())
    if s <= 0:
        return 0.0
    x_sorted = np.sort(x)
    n = x_sorted.size
    idx = np.arange(1, n + 1, dtype=float)
    g = (float((2.0 * (idx * x_sorted).sum()) / (n * s)) - (n + 1.0) / n)
    return float(max(0.0, min(1.0, g)))


def _utility_vector(scenario: ScenarioSpec, offer: Mapping[str, Any]) -> np.ndarray:
    return np.asarray([scenario.utilities[aid].utility(offer) for aid in scenario.agent_ids], dtype=float)


_PARETO_CACHE: dict[str, np.ndarray] = {}
_NASH_CACHE: dict[str, NashResult] = {}


def _scenario_cache_key(scenario: ScenarioSpec) -> str:
    # scenario_id already encodes key dimensions + random seed in our generator.
    return str(scenario.scenario_id)


def pareto_frontier_utilities(scenario: ScenarioSpec) -> np.ndarray:
    """
    Returns utility vectors on the Pareto frontier for the scenario outcome space.
    Intended for scenarios with manageable discrete outcome counts.
    """

    key = _scenario_cache_key(scenario)
    cached = _PARETO_CACHE.get(key)
    if cached is not None:
        return cached

    utils = np.asarray([_utility_vector(scenario, o) for o in enumerate_outcomes(scenario.issues)], dtype=float)
    if utils.size == 0:
        _PARETO_CACHE[key] = utils
        return utils

    # Incremental nondominated set maintenance (much faster than O(N^2) full comparisons).
    frontier: list[np.ndarray] = []

    def dominates(a: np.ndarray, b: np.ndarray) -> bool:
        return bool(np.all(a >= b) and np.any(a > b))

    for u in utils:
        dominated = False
        to_remove = []
        for j, f in enumerate(frontier):
            if dominates(f, u):
                dominated = True
                break
            if dominates(u, f):
                to_remove.append(j)
        if dominated:
            continue
        for j in reversed(to_remove):
            frontier.pop(j)
        frontier.append(u)

    out = np.asarray(frontier, dtype=float)
    _PARETO_CACHE[key] = out
    return out


def pareto_efficiency_score(scenario: ScenarioSpec, achieved_utilities: Mapping[str, float]) -> float:
    """
    Score in [0,1]: 1 means achieved point is on (or extremely close to) Pareto frontier.
    Uses Euclidean distance to nearest frontier point, normalized.
    """

    u = np.asarray([float(achieved_utilities[aid]) for aid in scenario.agent_ids], dtype=float)
    frontier = pareto_frontier_utilities(scenario)
    if frontier.size == 0:
        return 0.0
    d = np.linalg.norm(frontier - u[None, :], axis=1).min()
    # Normalize by sqrt(dim) so max distance in [0,1]^k is sqrt(k)
    k = u.size if u.size > 0 else 1
    score = 1.0 - float(d / np.sqrt(k))
    return float(max(0.0, min(1.0, score)))


@dataclass(frozen=True)
class NashResult:
    utilities: dict[str, float]
    nash_product: float


def nash_solution(scenario: ScenarioSpec) -> NashResult:
    """
    Discrete Nash bargaining solution using (u_i - r_i)+ product.
    """

    key = _scenario_cache_key(scenario)
    cached = _NASH_CACHE.get(key)
    if cached is not None:
        return cached

    best_prod = -1.0
    best_u: np.ndarray | None = None
    r = np.asarray([scenario.utilities[aid].reservation_utility for aid in scenario.agent_ids], dtype=float)

    for offer in enumerate_outcomes(scenario.issues):
        u = _utility_vector(scenario, offer)
        surplus = np.clip(u - r, 0.0, None)
        prod = float(np.prod(surplus + 1e-9))
        if prod > best_prod:
            best_prod = prod
            best_u = u

    if best_u is None:
        res = NashResult(utilities={aid: 0.0 for aid in scenario.agent_ids}, nash_product=0.0)
        _NASH_CACHE[key] = res
        return res

    res = NashResult(
        utilities={aid: float(best_u[i]) for i, aid in enumerate(scenario.agent_ids)},
        nash_product=float(best_prod),
    )
    _NASH_CACHE[key] = res
    return res


def nash_distance(scenario: ScenarioSpec, achieved_utilities: Mapping[str, float]) -> float:
    """
    Euclidean distance in utility space to the Nash solution point (lower is better).
    """

    achieved = np.asarray([float(achieved_utilities[aid]) for aid in scenario.agent_ids], dtype=float)
    nash = nash_solution(scenario).utilities
    target = np.asarray([float(nash[aid]) for aid in scenario.agent_ids], dtype=float)
    return float(np.linalg.norm(achieved - target))

