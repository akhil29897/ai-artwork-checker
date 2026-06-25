"""Command-line interface.

  aicheck <image> [<image>...] [--json] [--no-neural] [--model M]
  aicheck check <image> ...            (explicit form, same thing)
  aicheck serve [--port 8000]          (launch the web UI)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .engine import analyze
from .verdict import Report, Verdict, Label, Tier, VERDICT_TEXT

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".heic"}

# ANSI
_C = {
    "red": "\033[31m", "grn": "\033[32m", "yel": "\033[33m", "blu": "\033[34m",
    "dim": "\033[2m", "bold": "\033[1m", "rst": "\033[0m", "cyan": "\033[36m",
}

_VERDICT_COLOR = {
    Verdict.AI_GENERATED: "red", Verdict.LIKELY_AI: "red",
    Verdict.HUMAN_OR_CAMERA: "grn", Verdict.LIKELY_HUMAN: "grn",
    Verdict.INCONCLUSIVE: "yel",
}
_LABEL_GLYPH = {Label.AI: "▲", Label.HUMAN: "●", Label.INCONCLUSIVE: "○", Label.ERROR: "✕"}
_LABEL_COLOR = {Label.AI: "red", Label.HUMAN: "grn", Label.INCONCLUSIVE: "yel", Label.ERROR: "dim"}


def _paint(s, color, on=True):
    return f"{_C[color]}{s}{_C['rst']}" if on else str(s)


def _bar(pct, width=22, on=True, color="cyan"):
    filled = round(pct / 100 * width)
    bar = "█" * filled + "░" * (width - filled)
    return _paint(bar, color, on)


def _collect(paths: list[str]) -> list[str]:
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in IMAGE_EXTS:
                        files.append(os.path.join(root, n))
        else:
            files.append(p)
    return files


def format_report(r: Report, color=True, verbose=False) -> str:
    title = os.path.basename(r.image.get("path", "image"))
    vc = _VERDICT_COLOR[r.verdict]
    lines = []
    lines.append(_paint(f"━━━ {title} " + "━" * max(4, 56 - len(title)), "dim", color))
    verdict_str = _paint(f"{VERDICT_TEXT[r.verdict].upper()}", vc, color)
    lines.append(f"  VERDICT    {_paint(verdict_str, 'bold', color)}  [{r.verdict.value}]")
    if r.band != "None":
        conf_line = f"  Confidence {_bar(r.confidence, on=color)} {r.confidence:.0f}%  ·  {r.band}"
    else:
        conf_line = f"  Confidence {_paint('—  (no confident verdict by design)', 'dim', color)}"
    lines.append(conf_line)
    # recommendation, wrapped
    rec = r.recommendation
    lines.append("")
    for chunk in _wrap(rec, 70):
        lines.append(f"  {_paint('┃', vc, color)} {chunk}")
    lines.append("")
    lines.append(f"  {_paint('Evidence', 'bold', color)}")
    for s in r.signals:
        glyph = _paint(_LABEL_GLYPH[s.label], _LABEL_COLOR[s.label], color)
        tier = _paint(f"[{s.tier.value}]", "dim", color)
        lines.append(f"   {glyph} {s.name} {tier}")
        lines.append(f"       {_paint(s.label.value, _LABEL_COLOR[s.label], color)} — {s.summary}")
        if verbose:
            for ev in s.evidence:
                for chunk in _wrap(ev, 64):
                    lines.append(f"         {_paint('· ' + chunk, 'dim', color)}")
    sha = r.image.get("sha256", "")[:16]
    lines.append(_paint(f"   {r.image.get('format','?')} {r.image.get('width')}×{r.image.get('height')}"
                        f"  ·  sha256:{sha}…", "dim", color))
    return "\n".join(lines)


def _wrap(text, width):
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        out.append(line)
    return out or [""]


def _run_check(args) -> int:
    color = sys.stdout.isatty() and not args.no_color and not args.json
    files = _collect(args.paths)
    if not files:
        print("No images found.", file=sys.stderr)
        return 2

    reports = []
    for f in files:
        if not os.path.isfile(f):
            print(_paint(f"skip (not a file): {f}", "yel", color), file=sys.stderr)
            continue
        try:
            r = analyze(f, use_neural=not args.no_neural, model=args.model)
        except Exception as e:
            print(_paint(f"error analyzing {f}: {e}", "red", color), file=sys.stderr)
            continue
        reports.append(r)
        if not args.json:
            print(format_report(r, color=color, verbose=args.verbose))
            print()

    if args.json:
        payload = [r.to_dict() for r in reports]
        print(json.dumps(payload[0] if len(payload) == 1 else payload, indent=2))
    return 0


def _run_serve(args) -> int:
    from .web import run as run_web
    run_web(host=args.host, port=args.port, use_neural=not args.no_neural, model=args.model)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aicheck",
        description="Evidence-first AI-artwork checker. Confident only with hard evidence.",
    )
    sub = p.add_subparsers(dest="cmd")

    c = sub.add_parser("check", help="analyze image file(s) or folder(s)")
    c.add_argument("paths", nargs="+", help="image files or directories")
    c.add_argument("--json", action="store_true", help="machine-readable JSON output")
    c.add_argument("--no-neural", action="store_true", help="skip the neural detector")
    c.add_argument("--model", help="override the neural model id")
    c.add_argument("--no-color", action="store_true", help="disable ANSI color")
    c.add_argument("-v", "--verbose", action="store_true", help="show full evidence bullets")
    c.set_defaults(func=_run_check)

    s = sub.add_parser("serve", help="launch the drag-and-drop web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-neural", action="store_true")
    s.add_argument("--model")
    s.set_defaults(func=_run_serve)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Convenience: `aicheck foo.png` == `aicheck check foo.png`
    if argv and argv[0] not in {"check", "serve", "-h", "--help"}:
        argv = ["check"] + argv
    args = build_parser().parse_args(argv)
    if not getattr(args, "cmd", None):
        build_parser().print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
