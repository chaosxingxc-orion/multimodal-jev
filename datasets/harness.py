"""Reference agent policy for Spoken JEV. All inputs are available before scoring."""
import math


REFERENCE_THRESHOLD = 0.5


def evidence_for_menu(menu, probabilities, kind):
    """Validate the scorer's evidence and retain the harness's original menu order."""
    if kind not in ("membership", "menu"):
        raise ValueError("Unknown evidence type")
    if not menu or not isinstance(probabilities, dict) or probabilities.keys() != set(menu):
        raise ValueError("Expected one probability per supplied candidate ID")
    ordered = {key: probabilities[key] for key in menu}
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
           for p in ordered.values()):
        raise ValueError("Expected finite probabilities in [0,1]")
    if kind == "menu" and abs(sum(ordered.values()) - 1) > 1e-4:
        raise ValueError("A menu-conditional Choice distribution must sum to 1")
    return ordered


def collect_membership(audio, context, criteria, score_one):
    """Query one criterion at a time. The callback returns one probability."""
    raw = {key: score_one(audio, context, criterion) for key, criterion in criteria.items()}
    return evidence_for_menu(criteria, raw, "membership")


def choose(evidence):
    """Closed Choice, breaking ties by the public menu order."""
    return max(evidence, key=evidence.__getitem__)


def select(membership):
    """Return every criterion that meets the fixed reference acceptance threshold."""
    return [key for key, p in membership.items() if p >= REFERENCE_THRESHOLD]
