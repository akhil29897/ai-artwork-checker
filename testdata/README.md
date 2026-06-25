# Test data

Image samples are **not** bundled in this repo. The real photographs and AI
images used for the benchmark come from Wikimedia Commons under a mix of
licenses, so redistributing them here would be a licensing headache.

What *is* here:

- **`make_fixtures.py`** — regenerate small synthetic fixtures that carry real
  generator/camera metadata (Stable Diffusion / ComfyUI / NovelAI text chunks,
  fake camera EXIF). These exercise the provenance + metadata tiers with no
  third-party images:

  ```bash
  ../.venv/bin/python make_fixtures.py
  ../aicheck.sh sd_a1111.png      # -> AI_GENERATED (metadata fingerprint)
  ../aicheck.sh camera.jpg        # -> LIKELY_HUMAN (camera EXIF)
  ```

- **`benchmark.py`** — compare neural detector models on a labeled set. Drop your
  own images named `ai_*.*` (AI-generated) and `real_*.*` / `realx_*.*` (real)
  into this folder, then:

  ```bash
  ../.venv/bin/python benchmark.py \
    haywoodsloan/ai-image-detector-deploy \
    Ateeqq/ai-vs-human-image-detector
  ```

The benchmark numbers quoted in the top-level README (9/11 confident-correct,
0 confident-wrong) were measured on a 6-AI / 5-real set assembled this way.
