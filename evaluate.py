import json
from pathlib import Path
import cv2
from sklearn.metrics import classification_report, confusion_matrix
from inference import Inspector

def main():
    inspector = Inspector()
    actual, predicted = [], []
    for label in inspector.labels:
        for path in sorted((Path("data/val") / label).glob("*")):
            image = cv2.imread(str(path))
            if image is None:
                continue
            scores = inspector.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            actual.append(label)
            predicted.append(max(scores, key=scores.get))
    if not actual:
        raise ValueError("No validation images found")
    report = classification_report(actual, predicted, labels=inspector.labels, output_dict=True, zero_division=0)
    result = {"split": "validation", "samples": len(actual), "labels": inspector.labels, "report": report, "confusion_matrix": confusion_matrix(actual, predicted, labels=inspector.labels).tolist()}
    Path("results").mkdir(exist_ok=True)
    Path("results/evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
