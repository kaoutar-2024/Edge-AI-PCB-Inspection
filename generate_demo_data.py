"""Generate paired synthetic PCB images for a controlled software benchmark."""
from pathlib import Path
import random
from PIL import Image, ImageDraw

def generate():
    for split, count, seed in [("train", 100, 42), ("val", 30, 91)]:
        rng = random.Random(seed)
        for label in ("normal", "defect"):
            (Path("data") / split / label).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            bg = (rng.randint(12,25), rng.randint(75,110), rng.randint(45,75))
            copper = (rng.randint(190,230), rng.randint(145,185), rng.randint(45,85))
            image = Image.new("RGB", (96,96), bg)
            draw = ImageDraw.Draw(image)
            traces = []
            for y in range(12,90,12):
                y += rng.randint(-2,2)
                traces.append(y)
                draw.line((8,y,88,y), fill=copper, width=4)
                for x in (8,88):
                    draw.ellipse((x-3,y-3,x+3,y+3),fill=copper)
            image.save(Path("data") / split / "normal" / f"{i:04d}.png")
            defective = image.copy()
            draw = ImageDraw.Draw(defective)
            y = rng.choice(traces)
            x = rng.randint(25,70)
            half = rng.randint(5,8)
            draw.rectangle((x-half,y-2,x+half,y+2),fill=bg)
            defective.save(Path("data") / split / "defect" / f"{i:04d}.png")

if __name__ == "__main__":
    generate()
