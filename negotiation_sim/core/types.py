from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence


class InfoCondition(str, Enum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    UNCERTAIN = "uncertain"


class DeadlineType(str, Enum):
    NONE = "none"
    SOFT = "soft"
    HARD = "hard"


class ProtocolType(str, Enum):
    ALTERNATING_OFFERS = "alternating_offers"
    AUCTION = "auction"
    MEDIATED = "mediated"


@dataclass(frozen=True)
class Offer:
    """An offer is a concrete assignment for each issue."""

    values: Mapping[str, Any]


@dataclass(frozen=True)
class TraceEvent:
    episode_id: str
    scenario_id: str
    protocol: str
    round_idx: int
    proposer_id: str
    offer: Mapping[str, Any]
    accepted_by: str | None
    terminated: bool
    info_condition: str
    deadline_type: str
    time_fraction: float
    utilities: Mapping[str, float]


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: str
    scenario_id: str
    protocol: str
    agreement: bool
    rounds: int
    agreement_offer: Mapping[str, Any] | None
    utilities: Mapping[str, float]
    info_condition: str
    deadline_type: str
    seed: int


@dataclass(frozen=True)
class Issue:
    name: str
    values: Sequence[Any]

