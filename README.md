# AI Artwork Checker

An **evidence-first** tool that checks whether an image was AI-generated — built
around an honest premise:

> **No AI-image detector achieves zero false positives and zero false negatives.**
> Any product claiming that is selling snake oil. The real-world harm is false
> accusations (or false clearances) of artists.

So this tool is designed to **never give a confident answer it can't back up.**
It returns a strong verdict only when it has *hard evidence*. Otherwise it says
**Inconclusive** and shows you exactly what it found, instead of guessing.

## How it decides — three tiers of evidence

| Tier | Signal | Strength | What it reads |
|------|--------|----------|---------------|
| 1 | **Provenance (C2PA / Content Credentials)** | Hard — signed | Cryptographically signed manifests from Adobe Firefly, OpenAI/DALL·E, Microsoft, Google, etc., using the IPTC "digital source type" vocabulary. |
| 2 | **Metadata forensics** | Strong — editable | EXIF/XMP/PNG fingerprints: Stable Diffusion / ComfyUI / NovelAI generation blocks, generator Software tags — vs. real camera EXIF (make, model, exposure, lens, GPS). |
| 3 | **Neural detector (ensemble)** | Probabilistic — capped | A local ensemble of **two** differently-trained open-source models, for the common case where metadata has been stripped (screenshots, social media). When the two models disagree, confidence is cut toward `INCONCLUSIVE`. Reported as a calibrated %, **never** as "Definitive". |

The aggregator (`aicheck/verdict.py`) prioritizes hard evidence, uses the neural
model only as a fallback/corroborator, and collapses genuine **conflicts to
Inconclusive** on purpose.

### Verdicts you can get
- `AI_GENERATED` / `HUMAN_OR_CAMERA` — backed by **hard evidence**. Reliable.
- `LIKELY_AI` / `LIKELY_HUMAN` — strong or probabilistic lean. Treat as a lead.
- `INCONCLUSIVE` — genuinely undetermined (or signals conflict). Common for
  metadata-stripped web images.

## Setup

Requires Python 3.10+. One command builds an isolated virtual environment and
downloads the two-model detector ensemble (~700 MB; torch adds ~1–2 GB):

```bash
git clone https://github.com/akhil29897/ai-artwork-checker.git
cd ai-artwork-checker
./setup.sh
```

Remove everything later with `rm -rf .venv`.

## Usage

**Command line:**
```bash
./aicheck.sh path/to/image.png              # one image
./aicheck.sh -v photo.jpg                    # verbose evidence
./aicheck.sh ~/Pictures/album-art/           # whole folder
./aicheck.sh --json image.png                # machine-readable
./aicheck.sh --no-neural image.png           # provenance + metadata only (fast)
```

**Web UI (drag & drop):**
```bash
./aicheck.sh serve
# open http://127.0.0.1:8000
```
Everything runs locally — images are analyzed on your machine and never uploaded
to any third party.

## Validation

A labeled test set (6 AI images incl. the DALL·E 2 "astronaut", 5 real
photographs; images not redistributed — see [testdata/README.md](testdata/README.md))
scored through the full tool:

```
confident-correct: 9/11   honest-inconclusive: 2/11   CONFIDENT-WRONG: 0/11
```

The two "misses" are the images where the two detectors disagree — the tool returns
`INCONCLUSIVE` there rather than a confident wrong answer. Re-run the raw model
comparison with `.venv/bin/python testdata/benchmark.py <model-id> ...`. (For
reference, a single SDXL-only detector scored 5/11 with confident errors in both
directions — which is why the ensemble exists.)

## Honest limitations

- The neural layer can be fooled by **new generators** it wasn't trained on,
  by **heavy editing**, and by **compression/screenshots**. A `LIKELY_*` result
  is a lead to verify, not proof.
- Metadata can be **stripped or forged**. Absence of AI metadata does **not**
  clear an image; faked camera EXIF can mislead. The tool flags these conflicts.
- Provenance (C2PA) is the gold standard, but **most images carry none** — so its
  absence is uninformative, not exonerating.
- **Do not make a public accusation on a neural-only / `LIKELY_*` result.** Use
  hard-evidence verdicts for that, and corroborate.

## Project layout
```
aicheck/
  engine.py          orchestrates signals → Report
  verdict.py         data model + tiered aggregation (the honesty logic)
  context.py         load image once
  signals/
    provenance.py    C2PA / Content Credentials (+ raw-bytes fallback)
    metadata.py      EXIF / XMP / PNG-text forensics
    neural.py        local 2-model detector ensemble (disagreement-aware)
  cli.py             command line
  web.py             Flask app
webui/index.html     drag-and-drop UI
setup.sh             venv + deps + model
aicheck.sh           launcher
```

Swap or extend the ensemble with comma-separated model ids:
`AICHECK_MODEL="id1,id2,id3" ./aicheck.sh ...` or `--model "id1,id2"`.
Default ensemble: `haywoodsloan/ai-image-detector-deploy` + `Ateeqq/ai-vs-human-image-detector`.

## License

MIT — see [LICENSE](LICENSE). The bundled detector models are downloaded from the
Hugging Face Hub at setup time and are governed by their own licenses.

## Acknowledgements

Built with [Claude Code](https://claude.com/claude-code). Detection models:
[haywoodsloan/ai-image-detector-deploy](https://huggingface.co/haywoodsloan/ai-image-detector-deploy)
and [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector).
Provenance via the [Content Authenticity Initiative](https://contentauthenticity.org/) C2PA standard.
