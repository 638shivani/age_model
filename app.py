from pathlib import Path
import urllib.request
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

st.set_page_config(page_title="AgeLens", layout="centered")
st.title("AgeLens — Age Group Classifier")

# Matches alphabetical folder order from image_dataset_from_directory
CLASS_INFO = [
    ("adult", "Adult", "20–59 years"),
    ("child", "Child", "0–12 years"),
    ("senior", "Senior", "60+ years"),
    ("teenager", "Teenager", "13–19 years"),
]

MODEL_PATH = Path(__file__).resolve().parent / "agelens_model.keras"
DRIVE_FILE_ID = "https://colab.research.google.com/drive/1yLuuRZm9iCh1iQ1bRgp26qd_1yfNc_SV?usp=drive_link"  # Replace with your Google Drive file ID


def _download_model_if_missing():
    if MODEL_PATH.exists():
        return

    if DRIVE_FILE_ID == "PASTE_YOUR_DRIVE_FILE_ID_HERE":
        raise FileNotFoundError(
            "agelens_model.keras not found and DRIVE_FILE_ID is not set."
        )

    url = f"https://drive.google.com/uc?export=download&id={DRIVE_FILE_ID}"
    tmp_path = MODEL_PATH.with_suffix(".download")

    with st.spinner("Downloading agelens_model.keras from Google Drive..."):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(tmp_path, "wb") as out:
            data = resp.read()
            # Guard against Google Drive returning an HTML confirmation page instead of the model
            if data.lstrip().startswith(b"<!DOCTYPE") or data.lstrip().startswith(b"<html"):
                raise RuntimeError(
                    "Google Drive returned an HTML page instead of the model file. "
                    "Make sure the file is shared as 'Anyone with the link can view'."
                )
            out.write(data)

    tmp_path.replace(MODEL_PATH)


@st.cache_resource
def get_model():
    _download_model_if_missing()
    return load_model(MODEL_PATH)


@st.cache_resource
def get_face_detector():
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    if cascade_cls is None or data_mod is None:
        return None
    path = Path(data_mod.haarcascades) / "haarcascade_frontalface_default.xml"
    if not path.exists():
        return None
    detector = cascade_cls(str(path))
    return None if detector.empty() else detector


def crop_face(pil_img: Image.Image) -> Image.Image:
    rgb = np.array(pil_img.convert("RGB"))
    detector = get_face_detector()
    if detector is None:
        return pil_img.convert("RGB")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        return pil_img.convert("RGB")

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    pad_x, pad_y = int(0.15 * w), int(0.15 * h)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(rgb.shape[1], x + w + pad_x)
    y2 = min(rgb.shape[0], y + h + pad_y)
    return Image.fromarray(rgb[y1:y2, x1:x2])


model = get_model()

tab_upload, tab_cam = st.tabs(["Upload Image", "Use Camera"])
img_source = None

with tab_upload:
    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        img_source = Image.open(uploaded)

with tab_cam:
    cam_photo = st.camera_input("Take a photo")
    if cam_photo is not None:
        img_source = Image.open(cam_photo)

if img_source is not None:
    face_img = crop_face(img_source)
    resized = face_img.resize((224, 224))
    arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    arr = preprocess_input(arr)

    probs = model.predict(arr, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    _, top_label, top_range = CLASS_INFO[top_idx]

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.image(face_img, caption="Face cropped before classification", use_container_width=True)
    with col2:
        st.caption("PREDICTED CATEGORY")
        st.subheader(top_label)
        st.write(f"Estimated age range: **{top_range}**")

        st.markdown("### Class probabilities")
        for idx, (_, label, _) in enumerate(CLASS_INFO):
            p = float(probs[idx])
            st.write(f"**{label}** · {p * 100:.1f}%")
            st.progress(min(max(p, 0.0), 1.0))
