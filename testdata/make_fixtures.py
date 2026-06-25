"""Regenerate small SYNTHETIC fixtures to exercise the metadata layer.

These are tiny noise images carrying real generator/camera metadata signatures
(Stable Diffusion / ComfyUI / NovelAI text chunks, fake camera EXIF). They let
you test the provenance/metadata tiers without shipping any third-party images.

    python make_fixtures.py        # writes sd_a1111.png, comfyui.png, novelai.png,
                                    #        camera.jpg, blank.png
"""
import json, os, random
from PIL import Image
from PIL.PngImagePlugin import PngInfo

random.seed(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def noise(w=128, h=128):
    img = Image.new("RGB", (w, h))
    img.putdata([(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                 for _ in range(w * h)])
    return img


def main():
    # Stable Diffusion (AUTOMATIC1111) "parameters" chunk
    info = PngInfo()
    info.add_text("parameters", "masterpiece, detailed\nNegative prompt: blurry\n"
                  "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 12345, "
                  "Size: 512x512, Model hash: abc123, Model: dreamshaper")
    noise().save(os.path.join(HERE, "sd_a1111.png"), pnginfo=info)

    # ComfyUI prompt + workflow graph
    info2 = PngInfo()
    info2.add_text("prompt", json.dumps({"3": {"class_type": "KSampler"}}))
    info2.add_text("workflow", json.dumps({"nodes": [{"type": "KSampler"}], "links": []}))
    noise().save(os.path.join(HERE, "comfyui.png"), pnginfo=info2)

    # NovelAI software tag
    info3 = PngInfo()
    info3.add_text("Software", "NovelAI")
    info3.add_text("Comment", json.dumps({"steps": 28}))
    noise().save(os.path.join(HERE, "novelai.png"), pnginfo=info3)

    # Camera capture EXIF (make/model/exposure/lens/date)
    exif = Image.Exif()
    exif[0x010F] = "Canon"
    exif[0x0110] = "Canon EOS 5D Mark IV"
    exif[0x0131] = "Adobe Photoshop Lightroom"
    exif[0x8769] = {0x829A: (1, 200), 0x829D: (28, 10), 0x8827: 200,
                    0x9003: "2023:05:01 12:00:00", 0xA434: "EF24-70mm f/2.8L"}
    noise().save(os.path.join(HERE, "camera.jpg"), exif=exif, quality=90)

    # No metadata at all
    noise().save(os.path.join(HERE, "blank.png"))
    print("wrote sd_a1111.png, comfyui.png, novelai.png, camera.jpg, blank.png")


if __name__ == "__main__":
    main()
