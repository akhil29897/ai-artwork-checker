"""Orchestration: load an image once, run every signal, aggregate a report.

A failure in any single signal is captured as an ERROR signal rather than
crashing the whole analysis — partial evidence is still useful.
"""

from __future__ import annotations

from .context import ImageContext
from .verdict import Signal, Tier, Label, Report, build_report
from .signals import provenance, metadata, neural


def _safe(fn, name, tier, *args) -> Signal:
    try:
        return fn(*args)
    except Exception as e:
        return Signal(name, tier, Label.ERROR, 0.0, f"{name} crashed.", [str(e)], {})


def analyze(path: str, *, use_neural: bool = True, model: str | None = None) -> Report:
    """Analyze one image and return a full evidence-first Report."""
    ctx = ImageContext.load(path)

    signals: list[Signal] = [
        _safe(provenance.run, "Provenance (C2PA / Content Credentials)", Tier.PROVENANCE, ctx),
        _safe(metadata.run, "Metadata forensics (EXIF / XMP / PNG)", Tier.METADATA, ctx),
    ]
    if use_neural:
        signals.append(_safe(lambda c: neural.run(c, model), "Neural detector", Tier.NEURAL, ctx))

    return build_report(signals, ctx.summary_dict())
