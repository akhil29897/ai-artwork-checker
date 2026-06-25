"""Shared per-image context, loaded once and passed to every signal."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from PIL import Image


@dataclass
class ImageContext:
    path: str
    raw: bytes                # full file bytes (for marker / XMP scans)
    image: Image.Image        # decoded PIL image (original mode preserved)
    fmt: str                  # e.g. "JPEG", "PNG"
    width: int
    height: int
    sha256: str

    @classmethod
    def load(cls, path: str) -> "ImageContext":
        with open(path, "rb") as f:
            raw = f.read()
        img = Image.open(path)
        img.load()
        return cls(
            path=path,
            raw=raw,
            image=img,
            fmt=(img.format or "UNKNOWN").upper(),
            width=img.width,
            height=img.height,
            sha256=hashlib.sha256(raw).hexdigest(),
        )

    def rgb(self) -> Image.Image:
        """An RGB copy for the neural model (handles RGBA/P/L/CMYK)."""
        if self.image.mode == "RGB":
            return self.image
        return self.image.convert("RGB")

    def summary_dict(self) -> dict:
        return {
            "path": self.path,
            "format": self.fmt,
            "width": self.width,
            "height": self.height,
            "bytes": len(self.raw),
            "sha256": self.sha256,
        }
