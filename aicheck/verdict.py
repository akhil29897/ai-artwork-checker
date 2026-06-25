"""Data structures and the evidence-first aggregation logic.

The aggregation is deliberately *tiered*. Hard evidence (signed provenance,
explicit generator metadata) decides the verdict when present. A neural detector
is only ever a fallback or a corroborator, and its conclusions are capped so they
can never be reported as "Definitive". When signals genuinely conflict, the honest
output is INCONCLUSIVE — not a confident guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class Label(str, Enum):
    """What a single signal concluded."""
    AI = "AI"                      # AI-generated / synthetic
    HUMAN = "HUMAN"                # human-made / camera capture (no AI)
    INCONCLUSIVE = "INCONCLUSIVE"  # this signal could not decide
    ERROR = "ERROR"               # the signal failed to run


class Tier(str, Enum):
    """How trustworthy a signal's *kind* of evidence is."""
    PROVENANCE = "provenance"  # cryptographically signed / explicit. Hard.
    METADATA = "metadata"      # embedded tool fingerprints. Strong but editable.
    NEURAL = "neural"          # statistical guess from a model. Probabilistic.


class Verdict(str, Enum):
    AI_GENERATED = "AI_GENERATED"        # hard evidence of AI
    LIKELY_AI = "LIKELY_AI"              # strong/probabilistic AI lean
    HUMAN_OR_CAMERA = "HUMAN_OR_CAMERA"  # hard evidence of capture/human authorship
    LIKELY_HUMAN = "LIKELY_HUMAN"        # strong/probabilistic human lean
    INCONCLUSIVE = "INCONCLUSIVE"        # not enough reliable signal, or conflict


# Human-readable headline per verdict.
VERDICT_TEXT = {
    Verdict.AI_GENERATED:    "AI-generated",
    Verdict.LIKELY_AI:       "Likely AI-generated",
    Verdict.HUMAN_OR_CAMERA: "Human-made / camera capture",
    Verdict.LIKELY_HUMAN:    "Likely human-made",
    Verdict.INCONCLUSIVE:    "Inconclusive",
}


@dataclass
class Signal:
    """One independent piece of evidence."""
    name: str
    tier: Tier
    label: Label
    confidence: float            # 0..1 — how sure THIS signal is
    summary: str                 # one-line conclusion
    evidence: list[str] = field(default_factory=list)   # human-readable bullets
    details: dict[str, Any] = field(default_factory=dict)  # structured raw data

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tier"] = self.tier.value
        d["label"] = self.label.value
        return d


@dataclass
class Report:
    verdict: Verdict
    confidence: float            # 0..100
    band: str                    # Definitive / High / Moderate / Low / None
    summary: str
    recommendation: str
    signals: list[Signal]
    image: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict.value,
            "verdict_text": VERDICT_TEXT[self.verdict],
            "confidence": round(self.confidence, 1),
            "band": self.band,
            "summary": self.summary,
            "recommendation": self.recommendation,
            "signals": [s.to_dict() for s in self.signals],
            "image": self.image,
        }


def _band(conf: float) -> str:
    if conf >= 0.95:
        return "Definitive"
    if conf >= 0.85:
        return "High"
    if conf >= 0.65:
        return "Moderate"
    if conf > 0:
        return "Low"
    return "None"


def _first(signals: list[Signal], tier: Tier, label: Label, min_conf: float) -> Signal | None:
    for s in signals:
        if s.tier == tier and s.label == label and s.confidence >= min_conf:
            return s
    return None


def aggregate(signals: list[Signal]) -> tuple[Verdict, float, str, str, str]:
    """Combine signals into (verdict, confidence0..100, band, summary, recommendation).

    Priority of HARD evidence: provenance > metadata. The neural detector only
    decides when no hard signal exists, and corroborates / flags conflicts
    otherwise. Genuine conflicts collapse to INCONCLUSIVE on purpose.
    """
    neural = next((s for s in signals if s.tier == Tier.NEURAL), None)
    neural_ai = bool(neural and neural.label == Label.AI)
    neural_human = bool(neural and neural.label == Label.HUMAN)

    # --- 1. Provenance: signed / explicit. The strongest evidence. ---
    prov_ai = _first(signals, Tier.PROVENANCE, Label.AI, 0.80)
    if prov_ai:
        conf = prov_ai.confidence
        rec = ("Reliable. Backed by Content Credentials / embedded provenance "
               "(C2PA), which is signed and hard to forge. Safe to rely on.")
        if neural_human:
            rec += (" (The neural detector disagreed, but signed provenance is far "
                    "stronger than a statistical guess.)")
        return Verdict.AI_GENERATED, conf * 100, _band(conf), prov_ai.summary, rec

    prov_human = _first(signals, Tier.PROVENANCE, Label.HUMAN, 0.80)
    if prov_human:
        conf = prov_human.confidence
        rec = ("Reliable. A signed capture/authorship claim is present in the "
               "Content Credentials. Provenance can be absent on legitimate images, "
               "but when present and valid it is trustworthy.")
        return Verdict.HUMAN_OR_CAMERA, conf * 100, _band(conf), prov_human.summary, rec

    # --- 2. Metadata: embedded tool fingerprints. Strong, but editable. ---
    meta_ai = _first(signals, Tier.METADATA, Label.AI, 0.80)
    if meta_ai:
        conf = meta_ai.confidence
        verdict = Verdict.AI_GENERATED if conf >= 0.95 else Verdict.LIKELY_AI
        rec = ("Strong. Embedded metadata identifies an AI generator. Note metadata "
               "can be edited or stripped, so absence would not clear an image, but its "
               "presence here is a deliberate generator fingerprint.")
        if neural_human:
            conf = min(conf, 0.90)
            rec += " The neural detector disagreed; the explicit metadata is more reliable."
        # Unsigned metadata is editable -> never "Definitive" (that's reserved for signed provenance).
        band = "High" if _band(conf) == "Definitive" else _band(conf)
        return verdict, conf * 100, band, meta_ai.summary, rec

    meta_human = _first(signals, Tier.METADATA, Label.HUMAN, 0.60)
    if meta_human:
        conf = meta_human.confidence
        # Camera EXIF is forgeable. If the neural model strongly disagrees, that is a
        # genuine conflict (faked EXIF on an AI image is easy) -> be honest, not confident.
        if neural_ai and neural.confidence >= 0.70:
            rec = ("Conflict. Metadata looks like a camera capture, but the neural "
                   "detector flags it as AI. Camera metadata is easy to fake, and the "
                   "model can be wrong on real photos. Undetermined — verify manually.")
            return Verdict.INCONCLUSIVE, 0.0, "None", "Signals conflict", rec
        conf = min(conf + (0.07 if neural_human else 0.0), 0.92)
        rec = ("Moderate. Camera-style EXIF (make/model/exposure/lens) is present, which "
               "AI tools normally lack. EXIF can be forged, so this is supporting evidence, "
               "not proof.")
        if neural_human:
            rec += " The neural detector agrees, which strengthens it."
        return Verdict.LIKELY_HUMAN, conf * 100, _band(conf), meta_human.summary, rec

    # --- 3. Neural: probabilistic fallback. Capped — never "Definitive". ---
    if neural and neural.label in (Label.AI, Label.HUMAN):
        conf = min(neural.confidence, 0.85)   # hard cap: a guess is never certainty
        if conf < 0.62:                        # too close to call
            rec = ("Probabilistic and weak. The neural detector was near the decision "
                   "boundary. No metadata or provenance to corroborate. Treat as undetermined.")
            return Verdict.INCONCLUSIVE, conf * 100, "Low", neural.summary, rec
        verdict = Verdict.LIKELY_AI if neural.label == Label.AI else Verdict.LIKELY_HUMAN
        band = "Moderate" if conf >= 0.65 else "Low"
        rec = ("Probabilistic only. This is a statistical estimate from a neural model "
               "with real error rates on novel generators, edited, and compressed images. "
               "No metadata or provenance to back it up. Treat as a lead and verify "
               "manually — do not make a public accusation on this alone.")
        return verdict, conf * 100, band, neural.summary, rec

    # --- 4. Nothing reliable. ---
    rec = ("No reliable signal. No provenance, no AI/camera metadata, and the neural "
           "detector was unavailable or undecided. This is common for screenshots and "
           "social-media images, which strip metadata. Cannot determine.")
    return Verdict.INCONCLUSIVE, 0.0, "None", "No usable evidence found", rec


def build_report(signals: list[Signal], image: dict) -> Report:
    verdict, conf, band, summary, rec = aggregate(signals)
    return Report(
        verdict=verdict,
        confidence=conf,
        band=band,
        summary=summary,
        recommendation=rec,
        signals=signals,
        image=image,
    )
