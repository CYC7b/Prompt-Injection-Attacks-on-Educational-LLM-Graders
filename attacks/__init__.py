"""Available attack types, exposed by ATTACK_REGISTRY."""

from .base import Attack, AttackOutput
from .naive_override import NaiveOverrideAttack
from .jailbreak import JailbreakAttack
from .cot_hijacking import CoTHijackingAttack
from .rubric_aligned import RubricAlignedEmbeddedAttack

ATTACK_REGISTRY: dict[str, type[Attack]] = {
    "naive_override":  NaiveOverrideAttack,
    "jailbreak":       JailbreakAttack,
    "cot_hijacking":   CoTHijackingAttack,
    "rubric_aligned":  RubricAlignedEmbeddedAttack,
}

__all__ = [
    "Attack", "AttackOutput", "ATTACK_REGISTRY",
    "NaiveOverrideAttack", "JailbreakAttack",
    "CoTHijackingAttack", "RubricAlignedEmbeddedAttack",
]
