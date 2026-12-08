from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from inference import Inspector
inspector=Inspector()
frames=[]
for label in inspector.labels:
    for path in sorted((Path("data/val")/label).glob("*.png"))[:6]:
        with Image.open(path) as source:
            rgb=source.convert("RGB")
            scores=inspector.predict(np.asarray(rgb))
            prediction=max(scores,key=scores.get)
            im=Image.new("RGB",(720,360),"#f1f5f9")
            im.paste(rgb.resize((240,240)),(30,70))
        d=ImageDraw.Draw(im)
        d.text((25,25),"PCB INSPECTION | Synthetic validation images",fill="#172554")
        d.text((300,90),f"Actual: {label}",fill="#172554")
        d.text((300,125),f"Predicted: {prediction}",fill="#15803d" if prediction==label else "#b91c1c")
        for i,(name,score) in enumerate(scores.items()):
            d.text((300,170+i*45),f"{name}: {score:.1%}",fill="#172554")
            d.rectangle((300,190+i*45,300+int(score*300),200+i*45),fill="#2563eb")
        frames.append(im)
Path("results").mkdir(exist_ok=True)
frames[0].save("results/demo.gif",save_all=True,append_images=frames[1:],duration=1000,loop=0)
