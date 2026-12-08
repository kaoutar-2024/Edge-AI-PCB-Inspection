"""Generate toy PCB-like images for pipeline smoke tests, not industrial validation."""
from pathlib import Path
import random
from PIL import Image, ImageDraw

def generate():
    for split, count, seed in [("train", 100, 42), ("val", 30, 91)]:
        rng = random.Random(seed)
        for label in ("normal", "defect"):
            folder = Path("data") / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                image = Image.new("RGB", (96,96), (18,95,65))
                draw = ImageDraw.Draw(image)
                for y in range(12,90,12):
                    offset = rng.randint(-3,3)
                    draw.line((8,y+offset,88,y+offset), fill=(210,170,65), width=3)
                    for x in (8,88):
                        draw.ellipse((x-3,y+offset-3,x+3,y+offset+3),fill=(220,190,90))
                if label == "defect":
                    x,y = rng.randint(25,70),rng.choice(range(12,90,12))
                    draw.rectangle((x-5,y-5,x+5,y+5),fill=(18,95,65))
                image.save(folder / f"{i:04d}.png")
if __name__ == "__main__":
    generate()
