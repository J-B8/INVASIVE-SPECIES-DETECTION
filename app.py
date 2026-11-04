"""Streamlit web app for multi-fish classification.

Pipeline: YOLO fish detector -> CLIP fish gate -> species classifier -> invasive flag.

Run:  streamlit run app.py
"""
import hashlib
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

from clip_gate import FishGate
import config
from predict import FishClassifier

st.set_page_config(page_title="Invasive Fish Detector", page_icon="🐟", layout="wide")

# Path to the fine-tuned single-class ("fish") YOLO weights. Override in config.py
# with DETECTOR_PATH = Path("models/fish_detector.pt") if you prefer.
DETECTOR_PATH = Path(getattr(config, "DETECTOR_PATH", "models/fish_detector.pt"))

MAX_SIDE = 2048
POSSIBLE_INVASIVE_MIN = 0.10
POSSIBLE_INVASIVE_MIN_TOP1 = 0.4
MIN_DETAIL = 2.0
NOT_FISH_BELOW = 0.3
CONFIDENT_OVERRIDE = 0.85
DET_IOU = 0.5          # NMS IoU used by YOLO
MAX_FISH = 10
CACHE_LIMIT = 60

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


# --------------------------------------------------------------------------- models
@st.cache_resource(show_spinner="Loading fish gate (CLIP)...")
def load_gate():
    return FishGate()


@st.cache_resource(show_spinner="Loading main species model...")
def load_classifier():
    return FishClassifier()


@st.cache_resource(show_spinner="Loading fish detector (YOLO)...")
def load_detector():
    return YOLO(str(DETECTOR_PATH))


# --------------------------------------------------------------------------- helpers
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


def detect_fish_boxes(detector, img: Image.Image, conf: float = 0.25, max_fish: int = MAX_FISH):
    """Run the single-class YOLO detector; returns [(xmin, ymin, xmax, ymax, score), ...]."""
    try:
        result = detector.predict(img, conf=conf, iou=DET_IOU, max_det=max_fish, verbose=False)[0]
    except Exception as e:
        st.warning(f"Detector error: {e}")
        return []

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    order = np.argsort(-scores)
    return [(*map(float, xyxy[i]), float(scores[i])) for i in order]


def crop_box(img: Image.Image, box, pad_pct: float = 0.08):
    w, h = img.size
    xmin, ymin, xmax, ymax = box[:4]
    pw, ph = (xmax - xmin) * pad_pct, (ymax - ymin) * pad_pct
    rect = (max(0, int(xmin - pw)), max(0, int(ymin - ph)),
            min(w, int(xmax + pw)), min(h, int(ymax + ph)))
    return img.crop(rect)


def annotate_image(img: Image.Image, detections: list) -> Image.Image:
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    for item in detections:
        box = item["box"][:4]
        res = item["res"]
        status = res["status"]
        color = "#e5484d" if status == "invasive" else ("#f5a524" if status == "uncertain" else "#30a46c")
        draw.rectangle(box, outline=color, width=5)
        label = "Unknown" if status in ("blank", "not_fish") else res["prediction"]
        text = f"#{item['id']}: {label}"
        bb = draw.textbbox((box[0], box[1]), text)
        draw.rectangle([bb[0] - 3, bb[1] - 3, bb[2] + 5, bb[3] + 3], fill=color)
        draw.text((box[0], box[1]), text, fill="#ffffff")
    return annotated


def analyze_full_photo(clf, gate, detector, img: Image.Image, top_k: int, threshold: float,
                       fam_min: float = 0.0, det_conf: float = 0.25):
    """Returns (detections, annotated_image). Each detection is a dict."""
    boxes = detect_fish_boxes(detector, img, conf=det_conf)
    detections = []

    if not boxes:  # fallback: classify the whole photo
        res, possible = analyze_crop(clf, gate, img, top_k, threshold, fam_min)
        w, h = img.size
        detections.append({"id": 1, "box": (0, 0, w, h, 0.0), "crop": img, "res": res,
                           "possible": possible, "whole_image": True})
        return detections, img

    for idx, box in enumerate(boxes, 1):
        crop = crop_box(img, box)
        res, possible = analyze_crop(clf, gate, crop, top_k, threshold, fam_min)
        detections.append({"id": idx, "box": box, "crop": crop, "res": res,
                           "possible": possible, "whole_image": False})
    return detections, annotate_image(img, detections)


# --------------------------------------------------------------------------- UI pieces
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


def results_to_rows(analyzed: list) -> list:
    """One CSV row per detected fish."""
    rows = []
    for _, name, _, detections, _ in analyzed:
        for d in detections:
            res = d["res"]
            rows.append({
                "file": name,
                "fish_id": d["id"],
                "detector_confidence": round(d["box"][4], 4),
                "whole_image_fallback": d["whole_image"],
                "prediction": res.get("prediction", "No fish detected"),
                "confidence": round(res.get("confidence", 0.0), 4),
                "status": res.get("status", "unknown"),
                "possible_invasive": "; ".join(t["species"] for t in d["possible"]),
            })
    return rows


# --------------------------------------------------------------------------- main
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🐟 Freshwater Multi-Fish Classifier</h1>'
                '<p>Deep learning multi-fish detection and species identification.</p></div>',
                unsafe_allow_html=True)

    if not config.MODEL_PATH.exists():
        st.error("No trained model found. Run `python train_model.py` first.")
        st.stop()
    if not DETECTOR_PATH.exists():
        st.error(f"No fish detector found at `{DETECTOR_PATH}`. "
                 "Train it with `yolo detect train data=fish.yaml model=yolo11n.pt` "
                 "and copy `best.pt` there.")
        st.stop()

    clf = load_classifier()
    gate = load_gate()
    detector = load_detector()

    with st.sidebar:
        st.header("Settings")
        det_conf = st.slider("Detection confidence", 0.05, 0.90, 0.25, 0.01)
        threshold = st.slider("Confidence threshold", 0.1, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
        top_k = st.slider("Top-K predictions", 1, 5, config.TOP_K)
        fam_min = 0.0

        if hasattr(clf, "protos") and clf.protos is not None:
            fam_min = st.slider("Fish-likeness cutoff", 0.0, 1.0,
                                min(round(clf.familiarity_min, 2), 1.0), 0.01)

        st.markdown("---")
        st.subheader("Model")
        st.write(f"**Detector:** YOLO ({DETECTOR_PATH.name})")
        st.write(f"**Backbone:** {clf.model_name}")
        st.write(f"**Species:** {len(clf.class_names)}")

    tab_up, tab_cam = st.tabs(["📁 Upload images", "📷 Camera"])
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
            if shot:
                st.session_state["cam_bytes"] = shot.getvalue()
        if st.session_state.get("cam_bytes"):
            if not camera_on and st.button("Remove captured photo"):
                del st.session_state["cam_bytes"]
                st.rerun()

    cam_bytes = st.session_state.get("cam_bytes")
    if cam_bytes:
        add_image("cam-" + hashlib.md5(cam_bytes).hexdigest()[:12], "camera.jpg", cam_bytes)

    if bad_files:
        st.warning("Could not read: " + ", ".join(bad_files))

    if not images:
        st.info("Upload or capture an image to begin.")
        return

    order = st.session_state.setdefault("order", [])
    for key, _, _ in images:
        if key not in order:
            order.append(key)
            st.session_state["focus"] = None

    # Cache results so slider/tab clicks don't re-run the whole pipeline.
    cache = st.session_state.setdefault("cache", {})
    if len(cache) > CACHE_LIMIT:
        cache.clear()

    analyzed = []
    for key, name, img in sorted(images, key=lambda t: order.index(t[0]), reverse=True):
        ckey = (key, round(det_conf, 2), round(threshold, 2), top_k, round(fam_min, 2))
        if ckey not in cache:
            with st.spinner(f"Analyzing {name}..."):
                cache[ckey] = analyze_full_photo(clf, gate, detector, img, top_k, threshold,
                                                 fam_min, det_conf)
        detections, annotated_img = cache[ckey]
        analyzed.append((key, name, img, detections, annotated_img))

    latest_key = analyzed[0][0]
    focus = st.session_state.get("focus")
    main_key = focus if any(a[0] == focus for a in analyzed) else latest_key
    main_item = next(a for a in analyzed if a[0] == main_key)
    others = [a for a in analyzed if a[0] != main_key]

    _, name, raw_img, detections, annotated_img = main_item
    whole = detections[0]["whole_image"]

    st.subheader(f"Results for {name}")
    with st.container(border=True):
        c1, c2 = st.columns([1.2, 1.3], gap="large")
        if whole:
            c1.image(raw_img, caption=f"{name} (no fish box found, classified whole image)")
        else:
            c1.image(annotated_img, caption=f"{name} ({len(detections)} fish detected)")

        with c2:
            if whole:
                show_result(detections[0]["res"], detections[0]["possible"], top_k)
            else:
                tabs = st.tabs([f"Fish #{d['id']}" for d in detections])
                for tab, d in zip(tabs, detections):
                    with tab:
                        st.image(d["crop"], width=180)
                        show_result(d["res"], d["possible"], top_k)

    if others:
        with st.expander(f"Previous photos ({len(others)})"):
            for key, o_name, o_img, o_dets, o_annotated in others:
                c1, c2, c3 = st.columns([1, 4, 1.5])
                c1.image(o_img if o_dets[0]["whole_image"] else o_annotated, width=64)
                n_fish = 0 if o_dets[0]["whole_image"] else len(o_dets)
                c2.write(f"**{o_name}** ({n_fish} fish detected)")
                if c3.button("View", key=f"view-{key}"):
                    st.session_state["focus"] = key
                    st.rerun()

    st.download_button("Download all results (CSV)",
                       pd.DataFrame(results_to_rows(analyzed)).to_csv(index=False),
                       "predictions.csv", "text/csv")


if __name__ == "__main__":
    main()