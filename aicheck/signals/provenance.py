"""Provenance signal — C2PA / Content Credentials.

This is the strongest evidence available. Adobe Firefly, OpenAI (DALL-E / ChatGPT
images), Microsoft, Google and others embed a signed C2PA manifest declaring how
the image was made, using the IPTC "digital source type" vocabulary. When present
and valid, it is cryptographically hard to forge.

Strategy:
  1. If the `c2pa` library is installed, read the manifest properly (best summary).
  2. Always also scan the raw bytes for the distinctive IPTC source-type tokens,
     which appear literally inside the embedded JSON assertions. This works even
     without the library and is a reliable backstop.
"""

from __future__ import annotations

import json

from ..context import ImageContext
from ..verdict import Signal, Tier, Label

# IPTC DigitalSourceType leaf values (http://cv.iptc.org/newscodes/digitalsourcetype/...).
# CRITICAL: only the *trained* types are generative AI. `algorithmicMedia` means pure
# procedural/mathematical generation (e.g. fractals) with NO training data — that is NOT
# what people mean by "AI", so treating it as AI would be a false positive.
_AI_TOKENS = [
    "trainedAlgorithmicMedia",             # made by a model trained on sampled data = GenAI
    "compositeWithTrainedAlgorithmicMedia",# composite that includes GenAI
]
_CAPTURE_TOKENS = [
    "digitalCapture",                      # photographed with a device
    "negativeFilm", "positiveFilm",
]
# Synthetic-or-authored but NOT AI: procedural/math media, or human digital art.
_PROCEDURAL_TOKENS = [
    "algorithmicMedia",                    # software/math generated, no training data
    "digitalArt",                          # created by a human digital artist
]

# claim_generator substrings that imply a generative-AI tool. Kept specific so legit
# human tools (e.g. "Affinity Designer") are never matched.
_AI_GENERATORS = [
    "firefly", "dall-e", "dall·e", "dalle", "openai", "chatgpt", "midjourney",
    "stable diffusion", "stability ai", "imagen", "leonardo.ai", "leonardo ai",
    "ideogram", "black forest", "flux.1", "runway ml", "google gemini",
    "microsoft designer", "bing image creator", "copilot",
]


def _scan_raw(raw: bytes) -> tuple[set[str], set[str], set[str], bool]:
    """Return (ai_tokens, capture_tokens, procedural_tokens, c2pa_present)."""
    ai = {t for t in _AI_TOKENS if t.encode() in raw}
    cap = {t for t in _CAPTURE_TOKENS if t.encode() in raw}
    # "algorithmicMedia" is a substring of "trainedAlgorithmicMedia"; only count it as
    # procedural when the trained (AI) form is absent, so AI always takes precedence.
    proc = {t for t in _PROCEDURAL_TOKENS if t.encode() in raw and not ai}
    c2pa_present = (b"c2pa" in raw and (b"jumbf" in raw or b"jumb" in raw)) or b"urn:c2pa" in raw
    return ai, cap, proc, c2pa_present


def _read_manifest(path: str) -> tuple[dict | None, str | None]:
    """Try to read a C2PA manifest store as a dict. Returns (store, error)."""
    # Newer API: c2pa.Reader
    try:
        from c2pa import Reader  # type: ignore
        try:
            reader = Reader.from_file(path)  # type: ignore[attr-defined]
        except AttributeError:
            with open(path, "rb") as f:
                reader = Reader(_mime(path), f)  # type: ignore[call-arg]
        return json.loads(reader.json()), None
    except ImportError:
        pass
    except Exception as e:  # no manifest, or read failure
        msg = str(e)
        if "no claim" in msg.lower() or "not found" in msg.lower() or "ManifestNotFound" in msg:
            return None, "none"
        # fall through to older API
    # Older API: c2pa.read_file
    try:
        import c2pa  # type: ignore
        js = c2pa.read_file(path, None)  # type: ignore[attr-defined]
        return json.loads(js), None
    except ImportError:
        return None, "no-lib"
    except Exception as e:
        m = str(e).lower()
        if "no claim" in m or "not found" in m or "manifestnotfound" in m:
            return None, "none"
        return None, f"error: {e}"


def _mime(path: str) -> str:
    p = path.lower()
    if p.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if p.endswith(".png"):
        return "image/png"
    if p.endswith(".webp"):
        return "image/webp"
    if p.endswith((".tif", ".tiff")):
        return "image/tiff"
    return "application/octet-stream"


def _analyze_store(store: dict) -> tuple[Label, float, str, list[str], dict]:
    """Inspect a parsed manifest store. Returns (label, conf, summary, evidence, details)."""
    evidence: list[str] = []
    active = store.get("active_manifest")
    manifests = store.get("manifests", {}) or {}
    manifest = manifests.get(active) or (next(iter(manifests.values())) if manifests else {})

    gen = manifest.get("claim_generator", "") or ""
    gen_info = manifest.get("claim_generator_info") or []
    if isinstance(gen_info, list):
        gen = " ".join([gen] + [str(g.get("name", "")) for g in gen_info if isinstance(g, dict)])
    gen_l = gen.lower()
    if gen.strip():
        evidence.append(f"Signed by: {gen.strip()}")

    # Look through assertions for an explicit digitalSourceType.
    source_types: list[str] = []
    for a in manifest.get("assertions", []) or []:
        label = a.get("label", "")
        data = a.get("data", {}) or {}
        for action in (data.get("actions") or []):
            st = action.get("digitalSourceType") or action.get("digital_source_type")
            if st:
                source_types.append(st)
        if "digitalSourceType" in data:
            source_types.append(data["digitalSourceType"])
        if "genai" in label.lower() or "generativeai" in label.lower():
            source_types.append("trainedAlgorithmicMedia")

    details = {"claim_generator": gen.strip(), "digital_source_types": source_types}

    blob = json.dumps(store).lower()
    ai_hit = any(t.lower() in blob for t in _AI_TOKENS) or any(g in gen_l for g in _AI_GENERATORS)
    cap_hit = any(t.lower() in blob for t in _CAPTURE_TOKENS)
    proc_hit = any(t.lower() in blob for t in _PROCEDURAL_TOKENS)

    if ai_hit:
        evidence.append("Manifest declares AI generation (trained-algorithmic media).")
        who = next((g for g in _AI_GENERATORS if g in gen_l), None)
        summary = f"Signed Content Credentials declare AI generation{f' ({gen.strip()})' if who else ''}."
        return Label.AI, 0.97, summary, evidence, details
    if cap_hit:
        evidence.append("Manifest declares a camera/device capture (digitalCapture).")
        return Label.HUMAN, 0.90, "Signed Content Credentials declare a camera capture.", evidence, details
    if proc_hit:
        evidence.append("Manifest declares procedural/algorithmic media or human digital art "
                        "(IPTC algorithmicMedia / digitalArt) — explicitly NOT AI-model generation.")
        return (Label.HUMAN, 0.85,
                "Signed provenance declares procedural / hand-authored creation, not AI.",
                evidence, details)

    evidence.append("A signed manifest is present but does not state AI vs capture explicitly.")
    return Label.INCONCLUSIVE, 0.40, "Content Credentials present but not decisive.", evidence, details


def run(ctx: ImageContext) -> Signal:
    name = "Provenance (C2PA / Content Credentials)"
    ai_raw, cap_raw, proc_raw, c2pa_present = _scan_raw(ctx.raw)
    store, err = _read_manifest(ctx.path)

    # Best case: we read a real manifest.
    if store:
        label, conf, summary, evidence, details = _analyze_store(store)
        details["source"] = "c2pa library"
        return Signal(name, Tier.PROVENANCE, label, conf, summary, evidence, details)

    # Library missing/failed, but the raw bytes carry the IPTC tokens literally.
    if ai_raw:
        return Signal(
            name, Tier.PROVENANCE, Label.AI, 0.90,
            "Embedded provenance declares AI generation (IPTC trained-algorithmic source type).",
            [f"Found provenance source-type token(s): {', '.join(sorted(ai_raw))}",
             "Read from embedded bytes; install the `c2pa` library for full manifest detail."],
            {"source": "raw-scan", "ai_tokens": sorted(ai_raw)},
        )
    if cap_raw:
        return Signal(
            name, Tier.PROVENANCE, Label.HUMAN, 0.85,
            "Embedded provenance declares a camera capture (IPTC digitalCapture).",
            [f"Found provenance source-type token(s): {', '.join(sorted(cap_raw))}"],
            {"source": "raw-scan", "capture_tokens": sorted(cap_raw)},
        )
    if proc_raw:
        return Signal(
            name, Tier.PROVENANCE, Label.HUMAN, 0.80,
            "Embedded provenance declares procedural/algorithmic media or human digital art (not AI).",
            [f"Found provenance source-type token(s): {', '.join(sorted(proc_raw))}",
             "This IPTC type is software/math-generated or hand-authored, not AI-model output."],
            {"source": "raw-scan", "procedural_tokens": sorted(proc_raw)},
        )
    if c2pa_present:
        hint = "" if err != "no-lib" else " Install the `c2pa` library (see setup) to decode it."
        return Signal(
            name, Tier.PROVENANCE, Label.INCONCLUSIVE, 0.30,
            "Content Credentials are present but could not be decoded here.",
            ["A C2PA manifest is embedded but its contents weren't readable." + hint],
            {"source": "raw-scan", "c2pa_present": True, "reader_error": err},
        )

    note = "No Content Credentials (C2PA) found. Most images today carry none, so this neither implicates nor clears the image."
    return Signal(name, Tier.PROVENANCE, Label.INCONCLUSIVE, 0.0, note,
                  [note], {"source": "raw-scan", "c2pa_present": False, "reader_error": err})
