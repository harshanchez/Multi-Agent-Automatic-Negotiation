from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass
class AgentBase:
    agent_id: str

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        raise NotImplementedError

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        raise NotImplementedError

