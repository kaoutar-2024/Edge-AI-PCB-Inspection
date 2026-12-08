import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from PIL import Image

out = Path("results")
result = json.loads((out/"evaluation.json").read_text())
fig, ax = plt.subplots(figsize=(6,5))
ConfusionMatrixDisplay(__import__("numpy").array(result["confusion_matrix"]), display_labels=result["labels"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Synthetic validation set")
fig.tight_layout()
fig.savefig(out/"confusion_matrix.png",dpi=160)
plt.close(fig)
fig, axes = plt.subplots(2,4,figsize=(9,5))
for row,label in enumerate(result["labels"]):
    for ax,path in zip(axes[row],sorted((Path("data/val")/label).glob("*.png"))[:4]):
        with Image.open(path) as image:
            ax.imshow(image)
        ax.set_title(label)
        ax.axis("off")
fig.suptitle("Synthetic PCB examples")
fig.tight_layout()
fig.savefig(out/"dataset_preview.png",dpi=160)
plt.close(fig)
