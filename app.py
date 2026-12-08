from pathlib import Path
import streamlit as st
import onnxruntime as ort
import numpy as np
from PIL import Image
st.title("PCB inspection")
file = st.file_uploader("PCB image",type=["png","jpg","jpeg"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img)
    if not Path("models/pcb.onnx").exists():
        st.warning("Train and export the model first.")
    else:
        session = ort.InferenceSession("models/pcb.onnx",providers=["CPUExecutionProvider"])
        x = np.asarray(img.resize((96,96)),dtype=np.float32)[None]
        scores = session.run(None,{session.get_inputs()[0].name:x})[0][0]
        labels = Path("models/classes.txt").read_text().splitlines()
        st.write(labels[int(np.argmax(scores))],float(np.max(scores)))
