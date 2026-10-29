"""Streamlit web app for multi-fish classification + GPS mapping.

Run:  streamlit run app.py
"""
import hashlib
import html
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ExifTags
from transformers import pipeline

from clip_gate import FishGate
import config
from predict import FishClassifier
from utils import is_invasive

st.set_page_config(page_title="Invasive Fish Detector", page_icon="🐟", layout="wide")

MAX_SIDE = 2048
POSSIBLE_INVASIVE_MIN = 0.10
MIN_DETAIL = 2.0
NOT_FISH_BELOW = 0.3
CONFIDENT_OVERRIDE = 0.85

TEST_METRICS = {
    "Test accuracy": "98.24%",
    "Top-3 accuracy": "99.53%",
    "Invasive precision": "0.992",
    "Invasive recall": "0.989",
    "Invasive F1": "0.991",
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

@st.cache_resource(show_spinner="Loading fish gate (CLIP)...")
def load_gate():
    return FishGate()

@st.cache_resource(show_spinner="Loading main species model...")
def load_classifier():
    return FishClassifier()

@st.cache_resource(show_spinner="Loading multi-fish object detector...")
def load_detector():
    return pipeline(task="zero-shot-object-detection", model="google/owlvit-base-patch32")

def extract_gps(img: Image.Image):
    """Extracts EXIF GPS coordinates and converts to decimal lat/lon."""
    try:
        exif = img.getexif()
        gps_ifd = exif.get_ifd(0x8825)
        if not gps_ifd:
            return None, None
        
        def to_dec(val, ref):
            d, m, s = val
            dec = float(d) + float(m)/60 + float(s)/3600
            return -dec if ref in ['S', 'W'] else dec
            
        lat = to_dec(gps_ifd[2], gps_ifd[1])
        lon = to_dec(gps_ifd[4], gps_ifd[3])
        return lat, lon
    except Exception:
        return None, None

def load_image(data: bytes):
    try:
        img = Image.open(io.BytesIO(data))
        lat, lon = extract_gps(img)
        img.load()  
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        return img, lat, lon
    except Exception:
        return None, None, None

def looks_featureless(img: Image.Image) -> bool:
    g = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
    detail = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return float(detail) < MIN_DETAIL

POSSIBLE_INVASIVE_MIN_TOP1 = 0.4

def find_possible_invasive(res: dict) -> list:
    if res["status"] in ("invasive", "blank", "not_fish"):
        return []
    if res["confidence"] < POSSIBLE_INVASIVE_MIN_TOP1:
        return []
    return [t for t in res["top_k"]
            if t["invasive"] and t["confidence"] >= POSSIBLE_INVASIVE_MIN]

def analyze_crop(clf, gate, img: Image.Image, top_k: int, threshold: float, fam_min: float = 0.0):
    if looks_featureless(img):
        return {"status": "blank", "top_k": []}, []

    res = clf.predict(img, top_k=max(top_k, 3), threshold=threshold)
    sure = res["status"] != "not_fish" and res["confidence"] >= CONFIDENT_OVERRIDE

    if not sure:
        score = gate.fish_score(img)
        res["fish_score"] = score
        if score < gate.threshold:
            return {"status": "not_fish", "prediction": "Not Fish",
                    "confidence": 0.0, "top_k": [], "fish_score": score}, []
        if res["status"] == "not_fish":
            res["status"] = "uncertain"

        fam = res.get("familiarity")
        if res["confidence"] < NOT_FISH_BELOW or (
                fam is not None and fam < fam_min and res["confidence"] < CONFIDENT_OVERRIDE):
            res["status"] = "uncertain"

    return res, find_possible_invasive(res)

def iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def detect_fish_boxes(detector, img: Image.Image, score_threshold: float = 0.15, max_fish: int = 10):
    try:
        raw_results = detector(img, candidate_labels=["a fish"], score_threshold=score_threshold)
    except Exception:
        return []

    sorted_res = sorted(raw_results, key=lambda x: x["score"], reverse=True)
    boxes = []
    for item in sorted_res:
        b = item["box"]
        box_tuple = (b["xmin"], b["ymin"], b["xmax"], b["ymax"])
        if not any(iou(box_tuple, existing) > 0.35 for existing in boxes):
            boxes.append(box_tuple)
            if len(boxes) >= max_fish:
                break
    return boxes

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
        color = "#e5484d" if status == "invasive" else ("#f5a524" if status == "uncertain" else "#30a46c")
        
        draw.rectangle(box, outline=color, width=5)
        text = f"#{idx}: {item['res']['prediction']}" if status not in ("blank", "not_fish") else f"#{idx}: Unknown"
        bbox = draw.textbbox((box[0], box[1]), text)
        draw.rectangle([bbox[0]-3, bbox[1]-3, bbox[2]+5, bbox[3]+3], fill=color)
        draw.text((box[0], box[1]), text, fill="#ffffff")
        
    return annotated

def analyze_full_photo(clf, gate, detector, img: Image.Image, top_k: int, threshold: float, fam_min: float = 0.0, det_threshold: float = 0.15):
    boxes = detect_fish_boxes(detector, img, score_threshold=det_threshold)
    
    if not boxes:
        res, possible = analyze_crop(clf, gate, img, top_k, threshold, fam_min)
        w, h = img.size
        return [(0, (0, 0, w, h), img, res, possible)], img

    detections = []
    
    # NOTE: If batch processing is implemented in predict.py, you would gather all cropped 
    # images here, pass them to clf.predict_batch(crops), and zip the results. 
    # For now, we fall back to sequential loop to maintain compatibility with your existing model class.
    for idx, box in enumerate(boxes):
        cropped = crop_box(img, box)
        res, possible = analyze_crop(clf, gate, cropped, top_k, threshold, fam_min)
        detections.append({"id": idx + 1, "box": box, "crop": cropped, "res": res, "possible": possible})
        
    annotated_img = annotate_image(img, detections)
    return detections, annotated_img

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
        st.markdown(card("uncertain", "🤔 No confident match", "Not sure",
                         f"Closest species is <b>{best}</b> ({pct})."), unsafe_allow_html=True)
    else:
        st.markdown(card("ok", "✅ Not on the invasive list", res["prediction"],
                         f"Confidence {pct}"), unsafe_allow_html=True)

    if possible:
        names = ", ".join(f"{html.escape(t['species'])} ({t['confidence']:.0%})" for t in possible)
        st.markdown(card("uncertain", "🔎 Possible invasive species", "Check predictions",
                         f"<b>{names}</b> appear among top predictions."), unsafe_allow_html=True)

    if res.get("top_k"):
        st.markdown(bars(res["top_k"][:top_k]), unsafe_allow_html=True)

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🐟 Freshwater Multi-Fish Classifier</h1>'
                '<p>Deep learning multi-fish detection and GPS invasive species tracking.</p></div>',
                unsafe_allow_html=True)

    if not config.MODEL_PATH.exists():
        st.error("No trained model found. Run `python train_model.py` first.")
        st.stop()
        
    clf = load_classifier()
    gate = load_gate()
    detector = load_detector()

    with st.sidebar:
        st.header("Settings")
        det_threshold = st.slider("Detection Sensitivity", 0.05, 0.50, 0.15, 0.01)
        threshold = st.slider("Confidence threshold", 0.1, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
        top_k = st.slider("Top-K predictions", 1, 5, config.TOP_K)
        fam_min = 0.0
        
        if hasattr(clf, 'protos') and clf.protos is not None:
            fam_min = st.slider("Fish-likeness cutoff", 0.0, 1.0, min(round(clf.familiarity_min, 2), 1.0), 0.01)
            
        st.markdown("---")
        st.subheader("Model")
        st.write(f"**Backbone:** {clf.model_name}")
        st.write(f"**Species:** {len(clf.class_names)}")

    tab_up, tab_cam = st.tabs(["📁 Upload images", "📷 Camera"])
    images, bad_files, seen_keys = [], [], set()

    def add_image(key: str, name: str, data: bytes):
        img, lat, lon = load_image(data)
        if img is None:
            bad_files.append(name)
        elif key not in seen_keys:  
            seen_keys.add(key)
            images.append((key, name, img, lat, lon))

    with tab_up:
        files = st.file_uploader("Upload fish photos (with GPS enabled)", type=["jpg", "jpeg", "png", "webp"],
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
    for key, _, _, _, _ in images:
        if key not in order:
            order.append(key)
            st.session_state["focus"] = None  
            
    analyzed = []
    map_data = [] # Gather coordinates for map
    
    for key, name, img, lat, lon in sorted(images, key=lambda t: order.index(t[0]), reverse=True):
        detections, annotated_img = analyze_full_photo(clf, gate, detector, img, top_k, threshold, fam_min, det_threshold)
        analyzed.append((key, name, img, detections, annotated_img, lat, lon)) 
        
        # Log to map data
        if lat and lon and isinstance(detections, list) and isinstance(detections[0], dict):
            for d in detections:
                status = d["res"]["status"]
                if status not in ("blank", "not_fish"):
                    map_data.append({
                        "lat": lat, "lon": lon, 
                        "color": "#e5484d" if status == "invasive" else "#30a46c"
                    })

    latest_key = analyzed[0][0]
    focus = st.session_state.get("focus")
    main_key = focus if any(a[0] == focus for a in analyzed) else latest_key
    main = next(a for a in analyzed if a[0] == main_key)
    others = [a for a in analyzed if a[0] != main_key]

    _, name, raw_img, detections, annotated_img, m_lat, m_lon = main
    
    st.subheader(f"Results for {name}")
    if m_lat and m_lon:
        st.caption(f"📍 Location Data Found: {m_lat:.4f}, {m_lon:.4f}")
        
    with st.container(border=True):
        c1, c2 = st.columns([1.2, 1.3], gap="large")
        
        if isinstance(detections, list) and isinstance(detections[0], dict):
            c1.image(annotated_img, caption=f"{name} ({len(detections)} fish detected)")
        else:
            c1.image(raw_img, caption=name)
            
        with c2:
            if isinstance(detections, list) and isinstance(detections[0], dict):
                tabs = st.tabs([f"Fish #{d['id']}" for d in detections])
                for tab, d in zip(tabs, detections):
                    with tab:
                        st.image(d["crop"], width=180)
                        show_result(d["res"], d["possible"], top_k)
            else:
                _, _, _, res, possible = detections[0]
                show_result(res, possible, top_k)

    # Render Geographic Map if coordinates exist
    if map_data:
        st.markdown("---")
        st.subheader("🗺️ Geographic Detections")
        st.map(pd.DataFrame(map_data), latitude="lat", longitude="lon", color="color", zoom=12)

    # Previous Uploads List
    if others:
        with st.expander(f"Previous photos ({len(others)})"):
            for key, o_name, o_img, o_dets, o_annotated, o_lat, o_lon in others:
                c1, c2, c3 = st.columns([1, 4, 1.5])
                c1.image(o_annotated if isinstance(o_dets, list) and isinstance(o_dets[0], dict) else o_img, width=64)
                
                n_fish = len(o_dets) if isinstance(o_dets, list) and isinstance(o_dets[0], dict) else 1
                loc_txt = "📍" if o_lat else ""
                c2.write(f"**{o_name}** ({n_fish} fish) {loc_txt}")
                if c3.button("View", key=f"view-{key}"):
                    st.session_state["focus"] = key
                    st.rerun()

if __name__ == "__main__":
    main()