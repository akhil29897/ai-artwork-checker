"""aicheck — an honest, evidence-first AI-artwork checker.

No detector can achieve zero false positives / false negatives. This tool is
built around that reality: it only returns a confident verdict when it has hard
evidence (signed provenance or explicit generator metadata). Otherwise it tells
you it is uncertain and shows you why, instead of guessing and risking a false
accusation.
"""

from .engine import analyze
from .verdict import Report, Signal, Verdict, Label, Tier

__all__ = ["analyze", "Report", "Signal", "Verdict", "Label", "Tier"]
__version__ = "0.1.0"
