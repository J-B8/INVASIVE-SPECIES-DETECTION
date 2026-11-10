"""Streamlit web app for multi-fish classification.

Run:  streamlit run app.py
"""
import hashlib
import html
import io
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

import config
from predict import FishClassifier
from utils import is_invasive

st.set_page_config(page_title="Invasive Fish Detector", page_icon="🐟", layout="wide")

MAX_SIDE = 2048
POSSIBLE_INVASIVE_MIN = 0.10
MIN_DETAIL = 2.0
NOT_FISH_BELOW = 0.3
CONFIDENT_OVERRIDE = 0.85

SPECIES_INFO = {
    "Big Head Carp": "Hypophthalmichthys nobilis",
    "Catfish": "Clarias spp.",
    "Gold Fish": "Carassius auratus",
    "Gourami": "Trichopodus / Osphronemus spp.",
    "Grass Carp": "Ctenopharyngodon idella",
    "Indian Carp": "Catla catla, Labeo rohita, Cirrhinus mrigala",
    "Jaguar Gapote": "Parachromis managuensis",
    "Janitor Fish": "Pterygoplichthys spp.",
    "Knifefish": "Chitala / Notopterus spp.",
    "Mosquito Fish": "Gambusia affinis",
    "Pangasius": "Pangasianodon / Pangasius spp.",
    "Silver Barb": "Barbonymus gonionotus",
    "Silver Carp": "Hypophthalmichthys molitrix",
    "Tilapia": "Oreochromis spp.",
}
CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
footer {visibility: hidden;}

.hero {
    background: linear-gradient(135deg, #0ea5e9 0%, #0d9488 100%);
    border-radius: 18px; padding: 1.6rem 1.9rem; margin-bottom: 1.3rem; color: #fff;
}
.hero h1 {margin: 0; padding: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: .4rem 0 0; opacity: .93; font-size: 1.02rem;}

.result-card {
    border-radius: 14px; padding: 1rem 1.25rem; margin-bottom: .85rem;
    border: 1px solid rgba(128,128,128,.25); border-left-width: 6px;
    background: rgba(128,128,128,.08);
}
.result-card.invasive  {border-left-color: #e5484d; background: rgba(229,72,77,.12);}
.result-card.ok        {border-left-color: #30a46c; background: rgba(48,164,108,.12);}
.result-card.uncertain {border-left-color: #f5a524; background: rgba(245,165,36,.12);}
.result-card.blank     {border-left-color: #8b8d98;}
.result-card .tag  {font-size: .72rem; font-weight: 700; letter-spacing: .06em;
                    text-transform: uppercase; opacity: .85;}
.result-card .name {font-size: 1.65rem; font-weight: 700; line-height: 1.25; margin: .15rem 0;}
.result-card .sub  {opacity: .88; font-size: .93rem;}

.bars-title {font-size: .8rem; font-weight: 700; letter-spacing: .05em;
             text-transform: uppercase; opacity: .7; margin: .6rem 0 .2rem;}
.bar-row   {display: flex; align-items: center; gap: .7rem; margin: .4rem 0; font-size: .93rem;}
.bar-label {width: 38%; min-width: 120px;}
.bar-track {flex: 1; height: 10px; border-radius: 6px; background: rgba(128,128,128,.22); overflow: hidden;}
.bar-fill  {height: 100%; border-radius: 6px; background: #0ea5e9;}
.bar-fill.inv {background: #e5484d;}
.bar-val   {width: 3.8rem; text-align: right; font-variant-numeric: tabular-nums;}
.pill {font-size: .62rem; font-weight: 700; padding: .08rem .45rem; margin-left: .35rem;
       border-radius: 999px; background: rgba(229,72,77,.18); color: #e5484d;
       text-transform: uppercase; letter-spacing: .04em;}

[data-testid="stMetric"] {
    background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.25);
    border-radius: 14px; padding: .8rem 1rem;
}
</style>
"""

@st.cache_resource(show_spinner="Loading main species model...")
def load_classifier():
    return FishClassifier()

@st.cache_resource(show_spinner="Loading YOLO fish detector...")
def load_detector():
    return YOLO(str(config.DETECTOR_PATH))


def load_image(data: bytes):
    try:
        img = Image.open(io.BytesIO(data))
        img.load()  
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        return img
    except Exception:
        return None

def looks_featureless(img: Image.Image) -> bool:
    g = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
    detail = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return float(detail) < MIN_DETAIL

POSSIBLE_INVASIVE_MIN_TOP1 = 0.4


VERTICAL_RATIO = 1.15   # height/width above this = treat as vertical fish

def predict_best_orientation(clf, img: Image.Image, top_k: int, threshold: float):
    """Fish are usually horizontal in training data. If the crop is tall or
    roughly square, also try it rotated +/-90 deg and keep the most confident."""
    w, h = img.size
    ratio = h / max(w, 1)

    if ratio > VERTICAL_RATIO:          # clearly vertical: head up or head down
        candidates = [img.rotate(90, expand=True), img.rotate(-90, expand=True)]
    elif ratio > 1 / VERTICAL_RATIO:    # squarish: could be either way
        candidates = [img, img.rotate(90, expand=True), img.rotate(-90, expand=True)]
    else:                               # clearly horizontal: no extra cost
        candidates = [img]

    best_res, best_img = None, None
    for cand in candidates:
        r = clf.predict(cand, top_k=top_k, threshold=threshold)
        if best_res is None or r["confidence"] > best_res["confidence"]:
            best_res, best_img = r, cand
    return best_res, best_img

def analyze_crop(clf, img: Image.Image, top_k: int, threshold: float):
    if looks_featureless(img):
        return {"status": "blank", "top_k": []}, []

    res, img = predict_best_orientation(clf, img, max(top_k, 3), threshold)

    if res["status"] == "not_fish":
        return {"status": "not_fish", "prediction": "Not Fish",
                "confidence": 0.0, "top_k": []}, []

    if res["confidence"] < NOT_FISH_BELOW:
        res["status"] = "uncertain"

    return res, []

def iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def detect_fish_boxes(detector, img: Image.Image, score_threshold: float = 0.25, max_fish: int = 10):
    try:
        res = detector.predict(img, conf=score_threshold, iou=0.45,
                               max_det=max_fish, verbose=False)[0]
    except Exception:
        return []
    pairs = sorted(zip(res.boxes.conf.tolist(), res.boxes.xyxy.tolist()), reverse=True)
    return [tuple(box) for _, box in pairs]

def crop_box(img: Image.Image, box, pad_pct: float = 0.08):
    w, h = img.size
    xmin, ymin, xmax, ymax = box
    pw = (xmax - xmin) * pad_pct
    ph = (ymax - ymin) * pad_pct
    crop_rect = (
        max(0, int(xmin - pw)),
        max(0, int(ymin - ph)),
        min(w, int(xmax + pw)),
        min(h, int(ymax + ph))
    )
    return img.crop(crop_rect)

def annotate_image(img: Image.Image, detections: list) -> Image.Image:
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    
    for idx, item in enumerate(detections, 1):
        box = item["box"]
        status = item["res"]["status"]
        color = "#e5484d" if status == "invasive" else "#30a46c"
        color = "#e5484d" if status == "invasive" else ("#f5a524" if status == "uncertain" else "#30a46c")
        
        draw.rectangle(box, outline=color, width=5)
        res = item["res"]
        if status in ("blank", "not_fish"):
            text = f"#{idx}: Unknown"
        elif status == "uncertain":
            text = f"#{idx}: Not invasive"
        else:
            text = f"#{idx}: {res['prediction']}"
        bbox = draw.textbbox((box[0], box[1]), text)
        draw.rectangle([bbox[0]-3, bbox[1]-3, bbox[2]+5, bbox[3]+3], fill=color)
        draw.text((box[0], box[1]), text, fill="#ffffff")
        
    return annotated

def analyze_full_photo(clf, detector, img: Image.Image, top_k: int, threshold: float, det_threshold: float = 0.25):
    boxes = detect_fish_boxes(detector, img, score_threshold=det_threshold)

    if not boxes:
        res, possible = analyze_crop(clf, img, top_k, threshold)
        if res["status"] not in ("blank", "not_fish") and res["confidence"] < CONFIDENT_OVERRIDE:
            res = {"status": "not_fish", "prediction": "Not Fish",
                   "confidence": 0.0, "top_k": []}
            possible = []
        w, h = img.size
        return [(0, (0, 0, w, h), img, res, possible)], img
    
    detections = []
    for idx, box in enumerate(boxes):
        cropped = crop_box(img, box)
        res, possible = analyze_crop(clf, cropped, top_k, threshold)
        detections.append({"id": idx + 1, "box": box, "crop": cropped, "res": res, "possible": possible})

    return detections, annotate_image(img, detections)

def one_line(res: dict, possible: list) -> str:
    s, flag = res["status"], " (possible invasive)" if possible else ""
    if s == "invasive": return f"⚠️ Invasive: {res['prediction']} ({res['confidence']:.0%})"
    if s in ("blank", "not_fish"): return "📷 No fish detected"
    if s == "uncertain": return "🤔 Not sure" + flag
    return f"✅ {res['prediction']} ({res['confidence']:.0%})" + flag

def card(kind: str, tag: str, name: str, sub: str) -> str:
    return (f'<div class="result-card {kind}"><div class="tag">{tag}</div>'
            f'<div class="name">{html.escape(name)}</div><div class="sub">{sub}</div></div>')

def bars(top: list) -> str:
    rows = ""
    for t in top:
        width = max(t["confidence"] * 100, 0.5)
        fill = "bar-fill inv" if t["invasive"] else "bar-fill"
        pill = '<span class="pill">invasive</span>' if t["invasive"] else ""
        rows += (f'<div class="bar-row"><div class="bar-label">{html.escape(t["species"])}{pill}</div>'
                 f'<div class="bar-track"><div class="{fill}" style="width:{width:.1f}%"></div></div>'
                 f'<div class="bar-val">{t["confidence"] * 100:.1f}%</div></div>')
    return f'<div class="bars-title">Top predictions</div>{rows}'

def show_result(res: dict, possible: list, top_k: int):
    if res["status"] == "blank":
        st.markdown(card("blank", "📷 No fish detected", "Blank or featureless image",
                         "This region looks blank or featureless."), unsafe_allow_html=True)
        return
        
    if res["status"] == "not_fish":
        st.markdown(card("blank", "📷 Not a Fish", "Invalid Object",
                         "This region does not appear to be a recognized fish."), unsafe_allow_html=True)
        return

    pct = f"{res['confidence']:.1%}"
    best = html.escape(res["prediction"])
    if res["status"] == "invasive":
        st.markdown(card("invasive", "⚠️ Invasive species detected", res["prediction"],
                         f"Confidence {pct}"), unsafe_allow_html=True)
    elif res["status"] == "uncertain":
        st.markdown(card("ok", "✅ Not invasive", "No invasive species detected",
                         "This fish doesn't match any of the invasive species the model knows."),
                    unsafe_allow_html=True)
        return
    else:
        st.markdown(card("ok", "✅ Not on the invasive list", res["prediction"],
                         f"Confidence {pct}"), unsafe_allow_html=True)

    if possible:
        names = ", ".join(f"{html.escape(t['species'])} ({t['confidence']:.0%})" for t in possible)
        st.markdown(card("uncertain", "🔎 Possible invasive species", "Check predictions",
                         f"<b>{names}</b> appear among top predictions."), unsafe_allow_html=True)

    if res.get("top_k"):
        st.markdown(bars(res["top_k"][:top_k]), unsafe_allow_html=True)

@st.cache_data(show_spinner="Analyzing photo...", max_entries=32)
def cached_analysis(key, _img, _clf, _detector, top_k, threshold, det_threshold):
    return analyze_full_photo(_clf, _detector, _img, top_k, threshold, det_threshold)

def load_test_metrics():
    try:
        return json.loads((config.OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🐟 Freshwater Multi-Fish Classifier</h1>'
                '<p>Deep learning multi-fish detection and species identification.</p></div>',
                unsafe_allow_html=True)

    if not config.MODEL_PATH.exists() or not config.DETECTOR_PATH.exists():
        st.error("Missing model files. Expected the classifier and YOLO detector in the models/ folder.")
        st.stop()
    
    clf = load_classifier()
    detector = load_detector()

    with st.sidebar:
        st.header("Settings")
        det_threshold = st.slider("Detection Sensitivity (YOLO confidence)", 0.05, 0.90, 0.25, 0.01)
        threshold = st.slider("Confidence threshold", 0.1, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
        top_k = st.slider("Top-K predictions", 1, 5, config.TOP_K)
            
        st.markdown("---")
        st.subheader("Model")
        st.write(f"**Backbone:** {clf.model_name}")
        n_species = sum(1 for c in clf.class_names if c.lower() != "not_fish")
        st.write(f"**Species:** {n_species}")
        st.markdown("---")
        st.subheader("Test metrics")
        m = load_test_metrics()
        if m is None:
            st.caption("Run `python evaluate.py` to show metrics here.")
        else:
            def show(label, key, fmt):
                if key in m:
                    st.metric(label, fmt(m[key]))

            show("Test accuracy", "test_accuracy", lambda v: f"{v:.2%}")
            show("Top-3 accuracy", "top3_accuracy", lambda v: f"{v:.2%}")
            show("Macro F1", "macro_f1", lambda v: f"{v:.3f}")
            if "macro_precision" in m and "macro_recall" in m:
                st.caption(f"Macro precision {m['macro_precision']:.3f} · "
                           f"Macro recall {m['macro_recall']:.3f}")
            if "model_mtime" in m and config.MODEL_PATH.stat().st_mtime > m["model_mtime"] + 1:
                st.warning("Model is newer than these metrics. Re-run evaluate.py.")

    tab_up, tab_cam, tab_list = st.tabs(["📁 Upload images", "📷 Camera", "📋 Species list"])

    with tab_list:
        names = sorted(n for n in clf.class_names if n.lower() != "not_fish")
        st.caption(f"The model recognizes these {len(names)} invasive species.")
        rows = [{"Species": n, "Scientific name": SPECIES_INFO.get(n, "-")} for n in names]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    images, bad_files, seen_keys = [], [], set()

    def add_image(key: str, name: str, data: bytes):
        img = load_image(data)
        if img is None:
            bad_files.append(name)
        elif key not in seen_keys:  
            seen_keys.add(key)
            images.append((key, name, img))

    with tab_up:
        files = st.file_uploader("Upload fish photos", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True)
        for f in files or []:
            data = f.getvalue()
            add_image(hashlib.md5(data).hexdigest()[:12], f.name, data)
            
    with tab_cam:
        camera_on = st.checkbox("Turn on camera")
        if camera_on:
            shot = st.camera_input("Take a photo")
            if shot: st.session_state["cam_bytes"] = shot.getvalue()
        if st.session_state.get("cam_bytes"):
            if not camera_on and st.button("Remove captured photo"):
                del st.session_state["cam_bytes"]
                st.rerun()

    cam_bytes = st.session_state.get("cam_bytes")
    if cam_bytes:
        add_image("cam-" + hashlib.md5(cam_bytes).hexdigest()[:12], "camera.jpg", cam_bytes)

    if not images:
        st.info("Upload or capture an image to begin.")
        return

    order = st.session_state.setdefault("order", [])
    for key, _, _ in images:
        if key not in order:
            order.append(key)
            st.session_state["focus"] = None

    ordered = sorted(images, key=lambda t: order.index(t[0]), reverse=True)
    focus = st.session_state.get("focus")
    main_key = focus if any(t[0] == focus for t in ordered) else ordered[0][0]
    key, name, raw_img = next(t for t in ordered if t[0] == main_key)
    others = [t for t in ordered if t[0] != main_key]

    # Only the focused photo is analyzed, and the result is cached
    detections, annotated_img = cached_analysis(
    key, raw_img, clf, detector, top_k, threshold, det_threshold)

    st.subheader(f"Results for {name}")

    with st.container(border=True):
        c1, c2 = st.columns([1.2, 1.3], gap="large")
        multi = isinstance(detections[0], dict)

        if multi:
            c1.image(annotated_img, caption=f"{name} ({len(detections)} fish detected)")
        else:
            c1.image(raw_img, caption=name)

        with c2:
            if multi:
                tabs = st.tabs([f"Fish #{d['id']}" for d in detections])
                for tab, d in zip(tabs, detections):
                    with tab:
                        st.image(d["crop"], width=180)
                        show_result(d["res"], d["possible"], top_k)
            else:
                _, _, _, res, possible = detections[0]
                show_result(res, possible, top_k)

    if others:
        with st.expander(f"Previous photos ({len(others)})"):
            for o_key, o_name, o_img in others:
                c1, c2, c3 = st.columns([1, 4, 1.5])
                c1.image(o_img, width=64)
                c2.write(f"**{o_name}**")
                if c3.button("View", key=f"view-{o_key}"):
                    st.session_state["focus"] = o_key
                    st.rerun()

if __name__ == "__main__":
    main()