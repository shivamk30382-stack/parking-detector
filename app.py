import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Parking Detector", layout="centered")
st.title("Parking Slot Detector")
st.write("Upload a parking photo or take one with your camera.")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()

conf = st.slider("Confidence", 0.1, 0.9, 0.5, 0.05)

source = st.radio("Choose input", ["Upload photo", "Use camera"], horizontal=True)

if source == "Upload photo":
    file = st.file_uploader("Select a parking photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file is not None:
    image = Image.open(file).convert("RGB")

    with st.spinner("Checking parking slots..."):
        result = model.predict(source=np.array(image), conf=conf, iou=0.4, verbose=False)[0]

    names = result.names
    classes = result.boxes.cls.int().tolist()

    empty = sum(1 for c in classes if names[c] == "empty")
    occupied = sum(1 for c in classes if names[c] == "occupied")
    total = empty + occupied

    col1, col2, col3 = st.columns(3)
    col1.metric("Total", total)
    col2.metric("Free", empty)
    col3.metric("Occupied", occupied)

    plotted = result.plot(labels=False)
    st.image(plotted[:, :, ::-1], caption="Result", use_container_width=True)
