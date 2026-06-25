"""Neural signal — a local ENSEMBLE of open-source AI-image detectors.

This is the only probabilistic layer, and the only one that works when metadata
and provenance have been stripped (screenshots, social-media re-encodes). It is
also the layer most prone to error: any single detector trained on yesterday's
generators misses tomorrow's, and false-positives on edited/compressed photos.

To reduce both error types we run TWO independent, differently-trained detectors
and combine them:
  * They AGREE  -> a trustworthy (still capped "Moderate") probabilistic verdict.
  * They DISAGREE -> confidence is penalized toward INCONCLUSIVE, because genuine
    model disagreement is exactly when a single model would confidently lie.

Benchmarked default pair (see testdata/benchmark.py). Everything runs locally;
images never leave the machine. Override with AICHECK_MODEL (comma-separated
HF model ids) or --model.
"""

from __future__ import annotations

import os

from ..context import ImageContext
from ..verdict import Signal, Tier, Label

DEFAULT_MODELS = [
    "haywoodsloan/ai-image-detector-deploy",   # SwinV2, broad training
    "Ateeqq/ai-vs-human-image-detector",       # SigLIP2, recent
]

def _default_models() -> list[str]:
    env = os.environ.get("AICHECK_MODEL", "").strip()
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]
    return list(DEFAULT_MODELS)

# Cache loaded pipelines across calls (web server, batch CLI).
_PIPELINES: dict[str, object] = {}
_LOAD_ERRORS: dict[str, str] = {}

_AI_WORDS = ("ai", "artificial", "fake", "generated", "synthetic", "diffusion", "gan", "spoof")
_HUMAN_WORDS = ("human", "hum", "real", "camera", "authentic", "photo", "genuine", "natural", "nature")


def _bucket(text: str) -> str | None:
    t = text.lower()
    if any(w in t for w in _AI_WORDS):
        return "ai"
    if any(w in t for w in _HUMAN_WORDS):
        return "human"
    return None


def available() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _get_pipeline(model: str):
    if model in _PIPELINES:
        return _PIPELINES[model]
    try:
        from transformers import pipeline
    except ImportError:
        _LOAD_ERRORS[model] = "transformers/torch not installed"
        return None
    try:
        _PIPELINES[model] = pipeline("image-classification", model=model)
        return _PIPELINES[model]
    except Exception as e:
        _LOAD_ERRORS[model] = f"could not load '{model}': {e}"
        return None


def _model_p_ai(pipe, img) -> float | None:
    try:
        try:
            scores = pipe(img, top_k=None)  # all class scores, not just top-1
        except TypeError:
            scores = pipe(img)
    except Exception:
        return None
    a = h = 0.0
    for s in scores:
        b = _bucket(str(s["label"]))
        if b == "ai":
            a += float(s["score"])
        elif b == "human":
            h += float(s["score"])
    return a / (a + h) if (a + h) > 0 else None


def run(ctx: ImageContext, models: list[str] | str | None = None) -> Signal:
    name = "Neural detector (ensemble)"
    if isinstance(models, str):
        models = [m.strip() for m in models.split(",") if m.strip()]
    models = models or _default_models()

    if not available():
        return Signal(name, Tier.NEURAL, Label.INCONCLUSIVE, 0.0,
                      "Neural detector unavailable.",
                      ["Run ./setup.sh (or pip install torch transformers) to enable the neural layer."],
                      {"models": models})

    img = ctx.rgb()
    per_model = []
    for m in models:
        pipe = _get_pipeline(m)
        if pipe is None:
            per_model.append({"model": m, "p_ai": None, "error": _LOAD_ERRORS.get(m)})
            continue
        p = _model_p_ai(pipe, img)
        per_model.append({"model": m, "p_ai": None if p is None else round(p, 4)})

    valid = [d["p_ai"] for d in per_model if d.get("p_ai") is not None]
    details = {"models": per_model}
    if not valid:
        errs = "; ".join(f"{d['model']}: {d.get('error')}" for d in per_model)
        return Signal(name, Tier.NEURAL, Label.INCONCLUSIVE, 0.0,
                      "Neural detector could not run any model.", [errs or "no scores"], details)

    ensemble_p = sum(valid) / len(valid)
    spread = (max(valid) - min(valid)) if len(valid) > 1 else 0.0
    base_conf = max(ensemble_p, 1 - ensemble_p)
    # Penalize confidence by inter-model disagreement: full disagreement (spread~1)
    # cuts confidence ~35%, pushing the verdict toward INCONCLUSIVE in the aggregator.
    conf = base_conf * (1 - 0.35 * spread)

    pct = round(ensemble_p * 100)
    label = Label.AI if ensemble_p >= 0.5 else Label.HUMAN
    if label == Label.AI:
        summary = f"Ensemble estimates {pct}% likelihood of AI generation."
    else:
        summary = f"Ensemble estimates {100 - pct}% likelihood of being real/human-made."

    details.update({"ensemble_p_ai": round(ensemble_p, 4), "spread": round(spread, 4),
                    "confidence": round(conf, 4)})
    evidence = [f"{d['model'].split('/')[-1]}: P(AI)={d['p_ai']}" for d in per_model if d.get("p_ai") is not None]
    if spread >= 0.5:
        evidence.append(f"Models DISAGREE (spread {spread:.2f}); confidence reduced — treat as uncertain.")
    elif len(valid) > 1:
        evidence.append(f"Models agree (spread {spread:.2f}).")
    evidence.append("Statistical estimate only — weaker on novel generators, edits, and compression.")
    return Signal(name, Tier.NEURAL, label, conf, summary, evidence, details)
