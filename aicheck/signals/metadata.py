"""Metadata forensics — EXIF / XMP / PNG text chunks.

Two kinds of fingerprints, both circumstantial but strong:

  * AI tool traces — Stable Diffusion / A1111 "parameters", ComfyUI workflow JSON,
    NovelAI, or a Software/XMP tag naming a generator. These are deliberate and
    hard to produce by accident.
  * Camera traces — a coherent set of EXIF capture fields (Make/Model, exposure,
    aperture, ISO, lens, capture date, GPS) that generators normally don't write.

Metadata is editable and frequently stripped (screenshots, social media, Midjourney),
so absence proves nothing and presence is "strong" rather than "certain".
"""

from __future__ import annotations

import json
import re

from PIL import ExifTags

from ..context import ImageContext
from ..verdict import Signal, Tier, Label

# Software / generator names that imply AI generation.
_AI_SOFTWARE = [
    "stable diffusion", "automatic1111", "a1111", "comfyui", "comfy", "novelai",
    "invokeai", "midjourney", "dall-e", "dall·e", "dalle", "openai", "firefly",
    "stability ai", "leonardo", "ideogram", "fooocus", "flux", "imagen",
    "draw things", "diffusionbee", "nightcafe", "starryai", "playground ai",
]
# Editors: human involvement, but used on BOTH real and AI images -> neutral.
_EDITORS = ["photoshop", "lightroom", "gimp", "affinity", "capture one", "darktable",
            "pixelmator", "luminar", "snapseed", "paint.net"]

_CAPTURE_FIELDS = ["ExposureTime", "FNumber", "ISOSpeedRatings", "ISOSpeed",
                   "FocalLength", "DateTimeOriginal", "LensModel", "LensMake",
                   "ShutterSpeedValue", "ApertureValue", "ExposureProgram"]

_XMP_AI_HINTS = [
    "trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia",
    "midjourney", "stability", "stable diffusion", "dall-e", "dall·e",
    "adobe firefly", "made with ai", "generativeai", "ai generated",
]


def _exif_dict(img) -> dict:
    out: dict = {}
    try:
        exif = img.getexif()
    except Exception:
        return out
    if not exif:
        return out
    for k, v in exif.items():
        out[ExifTags.TAGS.get(k, str(k))] = v
    for ifd_id in (0x8769, 0x8825):  # ExifIFD, GPSIFD
        try:
            sub = exif.get_ifd(ifd_id)
        except Exception:
            sub = None
        if sub:
            table = ExifTags.GPSTAGS if ifd_id == 0x8825 else ExifTags.TAGS
            for k, v in sub.items():
                out[table.get(k, str(k))] = v
    return out


def _png_text(img) -> dict:
    text = {}
    for key, val in (getattr(img, "text", {}) or {}).items():
        text[key] = val
    for key, val in (img.info or {}).items():
        if isinstance(val, str) and key not in text:
            text[key] = val
    return text


def _extract_xmp(ctx: ImageContext, img) -> str:
    xmp = img.info.get("xmp") if img.info else None
    if isinstance(xmp, bytes):
        xmp = xmp.decode("utf-8", "ignore")
    if xmp:
        return xmp
    m = re.search(rb"<x:xmpmeta.*?</x:xmpmeta>", ctx.raw, re.DOTALL)
    return m.group(0).decode("utf-8", "ignore") if m else ""


def _looks_like_sd_params(text: dict) -> str | None:
    """Detect AUTOMATIC1111 / ComfyUI / NovelAI generation blocks."""
    params = text.get("parameters") or text.get("Parameters")
    if params and ("Steps:" in params or "Sampler:" in params or "CFG scale:" in params):
        return "Stable Diffusion (AUTOMATIC1111) generation parameters"
    # ComfyUI writes a 'prompt' and 'workflow' JSON graph.
    if ("prompt" in text and "workflow" in text):
        try:
            json.loads(text["workflow"])
            return "ComfyUI workflow graph"
        except Exception:
            return "ComfyUI workflow graph"
    if text.get("Software", "").lower().startswith("novelai") or "Comment" in text and "novelai" in str(text).lower():
        return "NovelAI generation metadata"
    if "sd-metadata" in text or "Dream" in text:
        return "Diffusion generation metadata"
    return None


def run(ctx: ImageContext) -> Signal:
    name = "Metadata forensics (EXIF / XMP / PNG)"
    img = ctx.image
    exif = _exif_dict(img)
    text = _png_text(img)
    xmp = _extract_xmp(ctx, img)
    xmp_l = xmp.lower()

    software = str(exif.get("Software", "") or text.get("Software", "") or "").strip()
    make = str(exif.get("Make", "") or "").strip()
    model = str(exif.get("Model", "") or "").strip()
    sw_l = software.lower()

    evidence: list[str] = []
    details = {"software": software, "make": make, "model": model,
               "exif_keys": sorted(exif.keys()), "text_keys": sorted(text.keys())}

    # --- AI fingerprints (strongest metadata evidence) ---
    sd = _looks_like_sd_params(text)
    if sd:
        evidence.append(f"Embedded {sd} found in the image's text chunks.")
        return Signal(name, Tier.METADATA, Label.AI, 0.96,
                      f"Carries {sd} — a direct generator fingerprint.", evidence, details)

    ai_sw = next((s for s in _AI_SOFTWARE if s in sw_l), None)
    if ai_sw:
        evidence.append(f"Software tag names an AI generator: '{software}'.")
        return Signal(name, Tier.METADATA, Label.AI, 0.93,
                      f"Software metadata names an AI tool ('{software}').", evidence, details)

    xmp_ai = next((h for h in _XMP_AI_HINTS if h in xmp_l), None)
    if xmp_ai:
        evidence.append(f"XMP metadata contains AI marker: '{xmp_ai}'.")
        return Signal(name, Tier.METADATA, Label.AI, 0.92,
                      "XMP metadata flags AI generation.", evidence, details)

    # --- Camera fingerprints ---
    capture_present = [f for f in _CAPTURE_FIELDS if f in exif]
    if make or model:
        details["capture_fields"] = capture_present
        n = len(capture_present)
        if n >= 1:
            conf = min(0.55 + 0.07 * n, 0.85)
            cam = model if (model and make and model.lower().startswith(make.lower())) \
                else f"{make} {model}".strip()
            evidence.append(f"Camera EXIF present: {cam or 'make/model'} with "
                            f"{n} capture field(s) ({', '.join(capture_present[:6])}).")
            if any(e in sw_l for e in _EDITORS):
                evidence.append(f"Also edited in '{software}' — consistent with a processed photo.")
            return Signal(name, Tier.METADATA, Label.HUMAN, conf,
                          f"Camera capture EXIF present ({cam or 'device make/model'}).",
                          evidence, details)
        evidence.append(f"Device make/model present ({make} {model}) but no exposure/lens fields.")
        return Signal(name, Tier.METADATA, Label.HUMAN, 0.45,
                      "Partial camera EXIF (make/model only).", evidence, details)

    # --- Editor only, or nothing decisive ---
    if any(e in sw_l for e in _EDITORS):
        evidence.append(f"Edited in '{software}'. Editors are used on both real and AI images, "
                        f"so this is neutral on its own.")
        return Signal(name, Tier.METADATA, Label.INCONCLUSIVE, 0.0,
                      "Only image-editor metadata present (neutral).", evidence, details)

    if not exif and not text and not xmp:
        evidence.append("No EXIF, XMP, or text metadata at all. Common for screenshots, "
                        "social-media re-encodes, and tools like Midjourney that strip metadata. "
                        "Neither implicates nor clears the image.")
        return Signal(name, Tier.METADATA, Label.INCONCLUSIVE, 0.0,
                      "No metadata present (stripped or never written).", evidence, details)

    evidence.append("Metadata present but no AI or camera fingerprint identified.")
    return Signal(name, Tier.METADATA, Label.INCONCLUSIVE, 0.0,
                  "No decisive metadata fingerprint.", evidence, details)
