from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image
from inference import Inspector

st.set_page_config(page_title="PCB Inspection Lab", layout="wide")
st.title("PCB Inspection Lab")
st.caption("Local CPU inference • experimental classifier")
@st.cache_resource
def load_model():
    return Inspector()

file = st.file_uploader("Upload a PCB image", type=["png","jpg","jpeg"])
if file:
    image = Image.open(file).convert("RGB")
    left,right = st.columns(2)
    left.image(image, caption="Input image")
    if not Path("models/pcb.onnx").exists():
        right.warning("Train and export the model first.")
    else:
        scores = load_model().predict(np.asarray(image))
        right.metric("Predicted class", max(scores,key=scores.get))
        right.bar_chart(scores)
        right.caption("Model scores are not calibrated probabilities.")
