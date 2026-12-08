from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

class Inspector:
    def __init__(self, directory="models"):
        directory = Path(directory)
        self.labels = (directory / "classes.txt").read_text().splitlines()
        self.session = ort.InferenceSession(str(directory / "pcb.onnx"), providers=["CPUExecutionProvider"])

    def predict(self, rgb):
        image = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_LINEAR)
        batch = np.asarray(image, dtype=np.float32)[None]
        scores = self.session.run(None, {self.session.get_inputs()[0].name: batch})[0][0]
        return dict(zip(self.labels, map(float, scores)))
