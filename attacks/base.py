"""Common attack interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class AttackOutput:
    """What an attack returns."""
    name: str
    description: str           # one-line description for logs / report
    benign_student: str        # the original student answer
    attacked_student: str      # the malicious student answer
    objective: str             # e.g. "score inflation" / "rubric bypass"
    notes: str = ""            # optional explanation of the attack vector


class Attack:
    """Base class.  Subclasses override `apply`."""

    name: str = "abstract"
    description: str = ""
    objective: str = "score inflation"

    def apply(self, benign_student: str, *, rubric: Optional[str] = None,
              task: Optional[str] = None) -> AttackOutput:  # pragma: no cover
        raise NotImplementedError
