"""Streamlit web app for freshwater fish classification + invasive species alerts.

Run:  streamlit run app.py
"""
import io

import pandas as pd
import streamlit as st
from PIL import Image

import config
from predict import FishClassifier

st.set_page_config(page_title="Invasive Fish Detector", page_icon="🐟", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_classifier():
    return FishClassifier()


def show_result(res: dict):
    pct = f"{res['confidence']:.1%}"
    if res["status"] == "invasive":
        st.error(f"⚠️ **INVASIVE SPECIES DETECTED: {res['prediction']}** ({pct})")
    elif res["status"] == "uncertain":
        st.warning(f"🤔 Low confidence. Best guess: **{res['prediction']}** ({pct}). "
                   "Try a clearer photo (whole fish, side view, good lighting).")
    else:
        st.success(f"✅ **{res['prediction']}** ({pct}), not on the invasive list.")
    df = pd.DataFrame(res["top_k"])
    df["confidence"] = (df["confidence"] * 100).round(1)
    df["invasive"] = df["invasive"].map({True: "Yes", False: "No"})
    st.dataframe(df.rename(columns={"species": "Species", "confidence": "Confidence (%)",
                                    "invasive": "Invasive?"}),
                 hide_index=True, use_container_width=True)


def main():
    st.title("🐟 Freshwater Fish Classifier & Invasive Species Detector")
    st.caption("Deep learning-based species identification with invasive species alerts.")

    if not config.MODEL_PATH.exists():
        st.error("No trained model found. Run `python train_model.py` first.")
        st.stop()
    clf = load_classifier()

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider("Confidence threshold", 0.1, 0.95, config.CONFIDENCE_THRESHOLD, 0.05)
        top_k = st.slider("Top-K predictions", 1, 5, config.TOP_K)
        st.markdown("---")
        st.write(f"**Backbone:** {clf.model_name}")
        st.write(f"**Species:** {len(clf.class_names)}")
        if clf.val_acc:
            st.write(f"**Val accuracy:** {clf.val_acc:.1%}")
        with st.expander("Invasive species list"):
            for n in sorted(config.INVASIVE_SPECIES):
                st.write(f"• {n}")
        st.caption("Predictions are an aid, not a substitute for expert identification. "
                   "Report suspected invasive species to local authorities.")

    tab_up, tab_cam = st.tabs(["📁 Upload images", "📷 Camera"])
    images = []
    with tab_up:
        files = st.file_uploader("Upload fish photos", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True)
        for f in files or []:
            images.append((f.name, Image.open(io.BytesIO(f.read()))))
    with tab_cam:
        shot = st.camera_input("Take a photo")
        if shot:
            images.append(("camera.jpg", Image.open(shot)))

    if not images:
        st.info("Upload or capture an image to begin.")
        return

    rows = []
    for name, img in images:
        res = clf.predict(img, top_k=top_k, threshold=threshold)
        rows.append({"file": name, "prediction": res["prediction"],
                     "confidence": round(res["confidence"], 4), "status": res["status"]})
        c1, c2 = st.columns([1, 1.3])
        c1.image(img, caption=name, use_container_width=True)
        with c2:
            show_result(res)
        st.divider()

    if len(rows) > 1:
        st.download_button("Download results (CSV)", pd.DataFrame(rows).to_csv(index=False),
                           "predictions.csv", "text/csv")


if __name__ == "__main__":
    main()
