from pathlib import Path
import urllib.request
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="AgeLens", page_icon="🔵", layout="centered")

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top, #0c1933 0%, #05070d 55%);
            color: #f1f5f9;
        }
        .ag-hero {
            background: linear-gradient(135deg, #0b1324 0%, #0f2347 100%);
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
        }
        .ag-kicker {
            color: #60a5fa;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .ag-title {
            color: #ffffff;
            font-size: 1.9rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        }
        .ag-sub {
            color: #94a3b8;
            font-size: 0.95rem;
            margin-top: 6px;
            margin-bottom: 0;
        }
        .ag-card {
            background: #0b1220;
            border: 1px solid rgba(59, 130, 246, 0.28);
            border-radius: 14px;
            padding: 18px 20px;
        }
        .ag-label {
            color: #60a5fa;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }
        .ag-pred {
            color: #ffffff;
            font-size: 1.65rem;
            font-weight: 700;
            margin: 4px 0 6px 0;
        }
        .ag-range {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin-bottom: 14px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #0b1220;
            border: 1px solid rgba(59, 130, 246, 0.25);
            border-radius: 10px;
            color: #cbd5e1;
            padding: 8px 16px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1d4ed8 !important;
            border-color: #60a5fa !important;
            color: #ffffff !important;
        }
        div[data-testid="stProgress"] > div > div > div {
            background: linear-gradient(90deg, #2563eb 0%, #60a5fa 100%);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ag-hero">
        <div class="ag-kicker">MobileNetV2 Vision</div>
        <h1 class="ag-title">AgeLens</h1>
        <p class="ag-sub">Upload a portrait or snap a camera photo to classify age group and age range.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Matches alphabetical folder order from image_dataset_from_directory
CLASS_INFO = [
    ("adult", "Adult", "20–59 years"),
    ("child", "Child", "0–12 years"),
    ("senior", "Senior", "60+ years"),
    ("teenager", "Teenager", "13–19 years"),
]

MODEL_PATH = Path(__file__).resolve().parent / "agelens_model.keras"
DRIVE_FILE_ID = "1kkBH3h4MtDXdwb17oFRFR-oDKozsr-Az"


def _download_model_if_missing():
    if MODEL_PATH.exists():
        return

    url = f"https://drive.google.com/uc?export=download&id={DRIVE_FILE_ID}"
    tmp_path = MODEL_PATH.with_suffix(".download")

    with st.spinner("Downloading agelens_model.keras from Google Drive..."):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
            data = resp.read()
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


def crop_face(pil_img: Image.Image):
    rgb = np.array(pil_img.convert("RGB"))
    detector = get_face_detector()
    if detector is None:
        return pil_img.convert("RGB"), False

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
    )
    if len(faces) == 0:
        return pil_img.convert("RGB"), False

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    pad_x, pad_y = int(0.15 * w), int(0.15 * h)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(rgb.shape[1], x + w + pad_x)
    y2 = min(rgb.shape[0], y + h + pad_y)
    return Image.fromarray(rgb[y1:y2, x1:x2]), True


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
    try:
        model = get_model()
    except Exception as e:
        st.error(f"Model load failed: {e}")
        st.stop()

    face_img, detected = crop_face(img_source)
    if not detected:
        st.warning(
            "No face detected — prediction used the full uncropped image and may be less accurate."
        )

    resized = face_img.resize((224, 224))
    arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)

    probs = model.predict(arr, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    _, top_label, top_range = CLASS_INFO[top_idx]

    col1, col2 = st.columns([1, 1.3], gap="medium")
    with col1:
        st.image(face_img, caption="Detected / Cropped Face", use_container_width=True)
    with col2:
        st.markdown(
            f"""
            <div class="ag-card">
                <div class="ag-label">Predicted Category</div>
                <div class="ag-pred">{top_label}</div>
                <div class="ag-range">Estimated age range: <strong>{top_range}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### Class Probabilities")
        for idx, (_, label, _) in enumerate(CLASS_INFO):
            p = float(probs[idx])
            st.write(f"**{label}** · {p * 100:.1f}%")
            st.progress(min(max(p, 0.0), 1.0))
