from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class UtilitySpec:
    """
    Utility function wrapper.

    - `reservation_utility`: minimum acceptable utility (walk-away threshold).
    - `utility_fn`: maps offer values -> utility in [0, 1] (recommended).
    """

    reservation_utility: float
    utility_fn: Callable[[Mapping[str, Any]], float]

    def utility(self, offer_values: Mapping[str, Any]) -> float:
        u = float(self.utility_fn(offer_values))
        if u != u:  # NaN guard
            return 0.0
        return u


def linear_additive_utility(
    *,
    issue_weights: Mapping[str, float],
    value_scores: Mapping[str, Mapping[Any, float]],
) -> Callable[[Mapping[str, Any]], float]:
    weights_sum = sum(float(w) for w in issue_weights.values())
    denom = weights_sum if weights_sum > 0 else 1.0

    def _u(offer: Mapping[str, Any]) -> float:
        total = 0.0
        for issue_name, weight in issue_weights.items():
            scores = value_scores.get(issue_name, {})
            total += float(weight) * float(scores.get(offer.get(issue_name), 0.0))
        return max(0.0, min(1.0, total / denom))

    return _u


def nonlinear_diminishing_returns(
    base_utility: Callable[[Mapping[str, Any]], float],
    *,
    curvature: float = 2.0,
) -> Callable[[Mapping[str, Any]], float]:
    curvature = max(0.25, float(curvature))

    def _u(offer: Mapping[str, Any]) -> float:
        u = max(0.0, min(1.0, float(base_utility(offer))))
        # concave transform favors balanced improvements
        return u ** (1.0 / curvature)

    return _u


def interdependent_utility(
    base_utility: Callable[[Mapping[str, Any]], float],
    *,
    interaction: Callable[[Mapping[str, Any]], float],
    interaction_weight: float = 0.2,
) -> Callable[[Mapping[str, Any]], float]:
    w = float(interaction_weight)

    def _u(offer: Mapping[str, Any]) -> float:
        u = max(0.0, min(1.0, float(base_utility(offer))))
        inter = float(interaction(offer))
        return max(0.0, min(1.0, u + w * inter))

    return _u

