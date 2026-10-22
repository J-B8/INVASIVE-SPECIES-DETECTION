"""Streamlit web app for freshwater fish classification + invasive species alerts.

Run:  streamlit run app.py
"""
import html
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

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
# Test-set results from the latest training run (update these after retraining).
TEST_METRICS = {
    "Test accuracy": "97.6%",
    "Top-3 accuracy": "99.3%",
    "Invasive precision": "0.993",
    "Invasive recall": "0.987",
    "Invasive F1": "0.990",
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


@st.cache_resource(show_spinner="Loading model...")
def load_classifier():
    return FishClassifier()


def load_image(data: bytes):
    """Return an RGB PIL image, or None if the bytes are not a readable image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()  # forces full decode so truncated/corrupt files fail here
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


def find_possible_invasive(res: dict) -> list:
    """Invasive species in the top-K that the main verdict doesn't already cover."""
    if res["status"] in ("invasive", "blank"):
        return []
    return [t for t in res["top_k"]
            if t["invasive"] and t["confidence"] >= POSSIBLE_INVASIVE_MIN]


def card(kind: str, tag: str, name: str, sub: str) -> str:
    """HTML result card. `name` is escaped; `sub` may contain trusted markup built below."""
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

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Confidence threshold", 0.1, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
        top_k = st.slider("Top-K predictions", 1, 5, config.TOP_K)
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
        st.caption("Predictions are an aid, not a substitute for expert identification. "
                   "Report suspected invasive species to local authorities.")

    st.info(f"ℹ️ This model only knows the **{len(clf.class_names)} species** it was trained on. "
            "Any other fish, or a non-fish photo, is forced into the closest of those species, "
            "so always check the confidence.")
    with st.expander(f"Supported species ({len(clf.class_names)})"):
        st.write(", ".join(f"{n} ⚠️" if is_invasive(n) else n for n in sorted(clf.class_names)))
        st.caption("⚠️ = on the invasive species list")

    tab_up, tab_cam = st.tabs(["📁 Upload images", "📷 Camera"])
    images, bad_files = [], []
    with tab_up:
        files = st.file_uploader("Upload fish photos", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True)
        for f in files or []:
            img = load_image(f.getvalue())
            if img is None:
                bad_files.append(f.name)
            else:
                images.append((f.name, img))
    with tab_cam:
        # camera_input starts the webcam as soon as it is rendered, so only render it on request.
        # The captured photo is kept in session_state so it survives turning the camera off.
        camera_on = st.checkbox("Turn on camera")
        if camera_on:
            shot = st.camera_input("Take a photo")
            if shot:
                st.session_state["cam_bytes"] = shot.getvalue()
        if st.session_state.get("cam_bytes"):
            if camera_on:
                st.caption("📸 A photo is saved. Take a new one to replace it, or turn the camera "
                           "off to remove it.")
            else:
                st.success("📸 Photo captured and saved.")
                if st.button("Remove captured photo"):
                    del st.session_state["cam_bytes"]
                    st.rerun()

    cam_bytes = st.session_state.get("cam_bytes")
    if cam_bytes:
        img = load_image(cam_bytes)
        if img is None:
            bad_files.append("camera photo")
        else:
            images.append(("camera.jpg", img))

    for name in bad_files:
        st.warning(f"Couldn't read **{name}**. The file may be corrupt or not a valid image, "
                   "so it was skipped.")

    if not images:
        st.info("Upload or capture an image to begin.")
        return

    # Run all predictions first so the summary can sit above the per-image results.
    # Always ask for at least 3 so the possible-invasive check has something to look at.
    results = []
    for name, img in images:
        res = clf.predict(img, top_k=max(top_k, 3), threshold=threshold)
        if looks_featureless(img):
            res["status"] = "blank"
        possible = find_possible_invasive(res)
        results.append((name, img, res, possible))

    n_invasive = sum(r["status"] == "invasive" for _, _, r, _ in results)
    n_review = sum(r["status"] in ("uncertain", "blank") or bool(p) for _, _, r, p in results)
    n_clear = len(results) - n_invasive - n_review

    st.subheader("Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Images", len(results))
    m2.metric("Invasive", n_invasive)
    m3.metric("Not invasive", n_clear)
    m4.metric("Needs review", n_review)
    st.caption("Needs review = low confidence, a blank image, or an invasive species among the top predictions.")

    st.subheader("Results")
    rows = []
    for name, img, res, possible in results:
        rows.append({"file": name, "prediction": res["prediction"],
                     "confidence": round(res["confidence"], 4), "status": res["status"],
                     "possible_invasive": "; ".join(t["species"] for t in possible)})
        with st.container(border=True):
            c1, c2 = st.columns([1, 1.3], gap="large")
            c1.image(img, caption=name)
            with c2:
                show_result(res, possible, top_k)

    if len(rows) > 1:
        st.download_button("Download results (CSV)", pd.DataFrame(rows).to_csv(index=False),
                           "predictions.csv", "text/csv")


if __name__ == "__main__":
    main()