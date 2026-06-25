"""Local web UI — drag-and-drop an image, get the evidence-first verdict.

Runs entirely on localhost. Uploaded images are written to a temp file, analyzed,
and deleted immediately. Nothing is sent to any third party.
"""

from __future__ import annotations

import os
import tempfile
import urllib.request

from .engine import analyze

_INDEX = os.path.join(os.path.dirname(__file__), "..", "webui", "index.html")


def _index_html() -> str:
    with open(_INDEX, "r", encoding="utf-8") as f:
        return f.read()


def create_app(use_neural: bool = True, model: str | None = None):
    try:
        from flask import Flask, request, jsonify
    except ImportError as e:
        raise SystemExit(
            "Flask is not installed. Run ./setup.sh, or: pip install flask"
        ) from e

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

    @app.get("/")
    def index():
        return _index_html()

    @app.get("/api/config")
    def config():
        from .signals import neural as nz
        models = [m.strip() for m in str(model).split(",")] if model else nz._default_models()
        return jsonify({"neural_enabled": use_neural and nz.available(), "models": models})

    @app.post("/api/check")
    def check():
        suffix = ".img"
        data = None
        if "image" in request.files:
            up = request.files["image"]
            suffix = os.path.splitext(up.filename or "")[1] or ".img"
            data = up.read()
        else:
            body = request.get_json(silent=True) or {}
            url = body.get("url") or request.form.get("url")
            if url:
                try:
                    with urllib.request.urlopen(url, timeout=20) as resp:
                        data = resp.read()
                    suffix = os.path.splitext(url.split("?")[0])[1] or ".img"
                except Exception as e:
                    return jsonify({"error": f"could not fetch URL: {e}"}), 400
        if not data:
            return jsonify({"error": "no image provided"}), 400

        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            tmp.write(data)
            tmp.close()
            report = analyze(tmp.name, use_neural=use_neural, model=model)
            d = report.to_dict()
            d["image"]["path"] = os.path.basename(getattr(up, "filename", "") or "image")
            return jsonify(d)
        except Exception as e:
            return jsonify({"error": f"analysis failed: {e}"}), 500
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    return app


def run(host: str = "127.0.0.1", port: int = 8000, use_neural: bool = True, model: str | None = None):
    app = create_app(use_neural=use_neural, model=model)
    from .signals import neural as nz
    warm = use_neural and nz.available()
    models = [m.strip() for m in str(model).split(",")] if model else nz._default_models()
    print(f"\n  aicheck web UI  →  http://{host}:{port}")
    print(f"  neural layer:   {'on — ' + ', '.join(models) if warm else 'off / not installed'}")
    print("  press Ctrl+C to stop\n")
    app.run(host=host, port=port, debug=False)
