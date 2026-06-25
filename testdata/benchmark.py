"""Benchmark candidate AI-image detectors on the labeled test set."""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
from PIL import Image
from transformers import pipeline

AI_WORDS=("ai","artificial","fake","generated","synthetic","diffusion","gan","spoof")
HUMAN_WORDS=("human","real","camera","authentic","photo","genuine","natural","nature","hum")

def bucket(label):
    t=str(label).lower()
    if any(w in t for w in AI_WORDS): return "ai"
    if any(w in t for w in HUMAN_WORDS): return "human"
    return None

def p_ai(scores):
    a=h=0.0
    for s in scores:
        b=bucket(s["label"])
        if b=="ai": a+=s["score"]
        elif b=="human": h+=s["score"]
    return a/(a+h) if (a+h)>0 else None

imgs=sorted(glob.glob("ai_*.*"))+sorted(glob.glob("real_cat.jpg"))+sorted(glob.glob("realx_*.*"))
truth={f:("AI" if os.path.basename(f).startswith("ai_") else "REAL") for f in imgs}

models=sys.argv[1:] or ["Organika/sdxl-detector"]
results={}
for m in models:
    print(f"\n### {m}", flush=True)
    try:
        pipe=pipeline("image-classification", model=m)
    except Exception as e:
        print("  load failed:", e); continue
    # show raw label space once
    try:
        sample=pipe(Image.open(imgs[0]).convert("RGB"), top_k=None)
        print("  labels:", [s["label"] for s in sample])
    except Exception as e:
        print("  infer failed:", e); continue
    correct=0; total=0; rows=[]
    for f in imgs:
        try:
            sc=pipe(Image.open(f).convert("RGB"), top_k=None)
            p=p_ai(sc)
        except Exception as e:
            p=None
        if p is None:
            rows.append((f,truth[f],"n/a","?")); continue
        pred="AI" if p>=0.5 else "REAL"
        ok = pred==truth[f]
        correct+=ok; total+=1
        rows.append((f,truth[f],f"{p:.2f}","✓" if ok else "✗"))
    results[m]=(correct,total)
    for f,t,p,ok in rows:
        print(f"   {ok} {os.path.basename(f):14} truth={t:4} P(AI)={p}")
    print(f"  ACCURACY: {correct}/{total}")

print("\n=== SUMMARY ===")
for m,(c,t) in results.items():
    print(f"  {c}/{t}  {m}")
