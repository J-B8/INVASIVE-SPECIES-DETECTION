"""Streamlit web app for freshwater fish classification + invasive species alerts.

Run:  streamlit run app.py
"""
import hashlib
import html
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import torch
from transformers import CLIPProcessor, CLIPModel

import config
from predict import FishClassifier
from utils import is_invasive

st.set_page_config(page_title="Invasive Fish Detector", page_icon="🐟", layout="wide")

# Longest image side is capped before inference/display (protects against huge uploads).
MAX_SIDE = 2048
# If the top prediction is NOT a confident invasive hit, but an invasive species shows up
# in the top-K with at least this probability, flag the image for review.
POSSIBLE_INVASIVE_MIN = 0.10
# Images with less fine detail than this (smooth fog, blank wall, covered lens) are rejected
# before classification. Lower it if real fish photos get rejected; raise it if blank frames slip through.
MIN_DETAIL = 2.0
# Below this top-1 confidence the image is treated as "not a known fish" and no species
# guess is shown (the model is closed-set, so junk like a ball still gets a "closest species").
# Tune it: too high hides hard real fish, too low lets junk show a guess.
NOT_FISH_BELOW = 0.3
# A low fish-likeness score alone doesn't reject an image if the model is at least this
# confident, so real fish with unusual features aren't thrown out. Raise it to reject more junk.
CONFIDENT_OVERRIDE = 0.85
# Test-set results from the latest training run (update these after retraining).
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

@st.cache_resource(show_spinner="Loading Binary Filter (CLIP)...")
def load_binary_filter():
    model_id = "openai/clip-vit-base-patch32"
    return CLIPModel.from_pretrained(model_id), CLIPProcessor.from_pretrained(model_id)

def is_actually_a_fish(img, model, processor, threshold=0.25):
    """Zero-shot text-image comparison to filter out non-fish objects."""
    texts = ["a photo of a fish", "a photo of a non-fish object, food, or item"]
    inputs = processor(text=texts, images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image.softmax(dim=1)[0]
    return probs[0].item() >= threshold

@st.cache_resource(show_spinner="Loading main species model...")
def load_classifier():
    return FishClassifier()

def load_image(data: bytes):
    """Return an RGB PIL image, or None if the bytes are not a readable image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()  
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        return img
    except Exception:
        return None

def looks_featureless(img: Image.Image) -> bool:
    """True for blank, foggy or covered-lens frames that have almost no fine detail."""
    g = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
    detail = np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    return float(detail) < MIN_DETAIL

POSSIBLE_INVASIVE_MIN_TOP1 = 0.4

def find_possible_invasive(res: dict) -> list:
    """Invasive species in the top-K that the main verdict doesn't already cover."""
    if res["status"] in ("invasive", "blank", "not_fish"):
        return []
    if res["confidence"] < POSSIBLE_INVASIVE_MIN_TOP1:
        return []
    return [t for t in res["top_k"]
            if t["invasive"] and t["confidence"] >= POSSIBLE_INVASIVE_MIN]

def analyze(clf, clip_model, clip_processor, img: Image.Image, top_k: int, threshold: float, fam_min: float = 0.0):
    """Run the two-stage model and apply the app-level checks."""
    if looks_featureless(img):
        return {"status": "blank", "top_k": []}, []
        
    # --- STAGE 1: CLIP Binary Filter ---
    if not is_actually_a_fish(img, clip_model, clip_processor):
        return {"status": "not_fish", "prediction": "Not Fish", "confidence": 0.0, "top_k": []}, []

    # --- STAGE 2: Main Species Classifier ---
    res = clf.predict(img, top_k=max(top_k, 3), threshold=threshold)
    
    fam = res.get("familiarity")
    if res["status"] != "not_fish" and (res["confidence"] < NOT_FISH_BELOW or (
            fam is not None and fam < fam_min and res["confidence"] < CONFIDENT_OVERRIDE)):
        res["status"] = "not_fish"
        
    return res, find_possible_invasive(res)

def needs_review(res: dict, possible: list) -> bool:
    return res["status"] in ("uncertain", "blank", "not_fish") or bool(possible)

def one_line(res: dict, possible: list) -> str:
    """Short status text for the previous-results list."""
    s, flag = res["status"], " (possible invasive)" if possible else ""
    if s == "invasive":
        return f"⚠️ Invasive: {res['prediction']} ({res['confidence']:.0%})"
    if s in ("blank", "not_fish"):
        return "📷 No fish detected"
    if s == "uncertain":
        return "🤔 Not sure" + flag
    return f"✅ {res['prediction']} ({res['confidence']:.0%})" + flag

def card(kind: str, tag: str, name: str, sub: str) -> str:
    """HTML result card."""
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
                         "This image looks blank, foggy or featureless, so it wasn't classified. "
                         "Check the lens and lighting, then try again."), unsafe_allow_html=True)
        return
        
    if res["status"] == "not_fish":
        st.markdown(card("blank", "📷 Not a Fish", "Invalid Image Detected",
                         "This image appears to be a random object, food, or landscape. "
                         "Please upload a clear photo of a fish."), unsafe_allow_html=True)
        return

    pct = f"{res['confidence']:.1%}"
    best = html.escape(res["prediction"])
    if res["status"] == "invasive":
        st.markdown(card("invasive", "⚠️ Invasive species detected", res["prediction"],
                         f"Confidence {pct}"), unsafe_allow_html=True)
    elif res["status"] == "uncertain":
        st.markdown(card("uncertain", "🤔 No confident match", "Not sure",
                         f"Closest species is <b>{best}</b> ({pct}), but the model isn't confident. "
                         "This also happens with non-fish or unclear photos. Try a clearer photo "
                         "(whole fish, side view, good lighting)."), unsafe_allow_html=True)
    else:
        st.markdown(card("ok", "✅ Not on the invasive list", res["prediction"],
                         f"Confidence {pct}"), unsafe_allow_html=True)

    if possible:
        names = ", ".join(f"{html.escape(t['species'])} ({t['confidence']:.0%})" for t in possible)
        st.markdown(card("uncertain", "🔎 Possible invasive species", "Check the top predictions",
                         f"<b>{names}</b> appear among the top predictions. "
                         "Verify with an expert before ruling it out."), unsafe_allow_html=True)

    if res.get("top_k"):
        st.markdown(bars(res["top_k"][:top_k]), unsafe_allow_html=True)

def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🐟 Freshwater Fish Classifier</h1>'
                '<p>Deep learning-based species identification with invasive species alerts.</p></div>',
                unsafe_allow_html=True)

    if not config.MODEL_PATH.exists():
        st.error("No trained model found. Run `python train_model.py` first.")
        st.stop()
        
    clf = load_classifier()
    clip_model, clip_processor = load_binary_filter()

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Confidence threshold", 0.1, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
        top_k = st.slider("Top-K predictions", 1, 5, config.TOP_K)
        fam_min = 0.0
        
        # FIXED: Check if attribute exists before accessing it to prevent AttributeError
        if hasattr(clf, 'protos') and clf.protos is not None:
            fam_min = st.slider("Fish-likeness cutoff", 0.0, 1.0,
                                min(round(clf.familiarity_min, 2), 1.0), 0.01,
                                help="Images whose features are less fish-like than this are "
                                     "rejected as 'not a known fish'.")
        else:
            st.caption("Fish-likeness check is off. Run build_prototypes.py to enable it.")
            
        st.markdown("---")
        st.subheader("Model")
        st.write(f"**Backbone:** {clf.model_name}")
        st.write(f"**Species:** {len(clf.class_names)}")
        if clf.val_acc:
            st.write(f"**Val accuracy:** {clf.val_acc:.1%}")
        st.subheader("Test-set results")
        for label, value in TEST_METRICS.items():
            st.write(f"{label}: **{value}**")
        with st.expander("Invasive species list"):
            for n in sorted(config.INVASIVE_SPECIES):
                st.write(f"• {n}")
        st.caption("Predictions are an aid, not a substitute for expert identification.")

    st.info(f"ℹ️ This model only knows the **{len(clf.class_names)} species** it was trained on. "
            "Any other fish, or a non-fish photo, is forced into the closest of those species, "
            "so always check the confidence.")
    with st.expander(f"Supported species ({len(clf.class_names)})"):
        st.write(", ".join(f"{n} ⚠️" if is_invasive(n) else n for n in sorted(clf.class_names)))
        st.caption("⚠️ = on the invasive species list")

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
            if camera_on:
                st.caption("📸 A photo is saved. Take a new one to replace it, or turn the camera off to remove it.")
            else:
                st.success("📸 Photo captured and saved.")
                if st.button("Remove captured photo"):
                    del st.session_state["cam_bytes"]
                    st.rerun()

    cam_bytes = st.session_state.get("cam_bytes")
    if cam_bytes:
        add_image("cam-" + hashlib.md5(cam_bytes).hexdigest()[:12], "camera.jpg", cam_bytes)

    for name in bad_files:
        st.warning(f"Couldn't read **{name}**. The file may be corrupt or not a valid image.")

    if not images:
        st.info("Upload or capture an image to begin.")
        return

    order = st.session_state.setdefault("order", [])
    for key, _, _ in images:
        if key not in order:
            order.append(key)
            st.session_state["focus"] = None  
            
    analyzed = []
    for key, name, img in sorted(images, key=lambda t: order.index(t[0]), reverse=True):
        res, possible = analyze(clf, clip_model, clip_processor, img, top_k, threshold, fam_min)
        analyzed.append((key, name, img, res, possible)) 

    latest_key = analyzed[0][0]
    focus = st.session_state.get("focus")
    main_key = focus if any(a[0] == focus for a in analyzed) else latest_key
    main = next(a for a in analyzed if a[0] == main_key)
    others = [a for a in analyzed if a[0] != main_key]

    st.subheader("Latest result" if main_key == latest_key else "Selected result")
    if main_key != latest_key and st.button("Back to latest photo"):
        st.session_state["focus"] = None
        st.rerun()
        
    _, name, img, res, possible = main
    with st.container(border=True):
        c1, c2 = st.columns([1, 1.3], gap="large")
        c1.image(img, caption=name)
        with c2:
            show_result(res, possible, top_k)
            if res.get("familiarity") is not None:
                st.caption(f"Fish-likeness: {res['familiarity']:.2f} (cutoff {fam_min:.2f})")

    if others:
        with st.expander(f"Previous results ({len(others)})"):
            n_invasive = sum(a[3]["status"] == "invasive" for a in analyzed)
            n_review = sum(needs_review(a[3], a[4]) for a in analyzed)
            n_clear = len(analyzed) - n_invasive - n_review
            st.caption(f"Across all {len(analyzed)} images: {n_invasive} invasive, "
                       f"{n_clear} not invasive, {n_review} need review.")
            for key, o_name, o_img, o_res, o_possible in others:
                c1, c2, c3 = st.columns([1, 4, 1.5])
                c1.image(o_img, width=64)
                c2.write(f"**{o_name}**")
                c2.caption(one_line(o_res, o_possible))
                if c3.button("View", key=f"view-{key}"):
                    st.session_state["focus"] = key
                    st.rerun()
            rows = [
                    {
                        "file": a[1],
                        "prediction": a[3].get("prediction", "No fish detected"),
                        "confidence": round(a[3].get("confidence", 0.0), 4),
                        "status": a[3].get("status", "unknown"),
                        "possible_invasive": "; ".join(
                            t["species"] for t in a[4]
                        ),
                    }
                    for a in analyzed
                ]
            st.download_button("Download all results (CSV)", pd.DataFrame(rows).to_csv(index=False),
                               "predictions.csv", "text/csv")

if __name__ == "__main__":
    main()