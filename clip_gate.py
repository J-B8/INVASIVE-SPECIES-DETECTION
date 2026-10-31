"""CLIP-based "is this a fish?" gate.

Two modes, chosen automatically:
  * probe     - logistic regression trained on CLIP image embeddings (clip_probe.pkl).
                Most accurate. Created by train_clip_probe.py.
  * zero-shot - many fish prompts vs. many non-fish prompts. Used if no probe file exists.
"""
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
PROBE_PATH = Path("clip_probe.pkl")
ZERO_SHOT_THRESHOLD = 0.40  # only used in zero-shot mode; tune on your failures

FISH_PROMPTS = [
    "a photo of a fish", "a photo of a catfish", "a dead fish on the ground",
    "fish in a bucket", "fish in a market", "a fish held in a hand",
    "a freshwater fish", "a fish on a wooden surface", "a fish on grass",
]
NONFISH_PROMPTS = [
    "a photo of a ball", "a photo of a banana", "a photo of a person",
    "a photo of a landscape", "a photo of grass", "a photo of a building",
    "a photo of a plate of food", "a photo of a car", "a photo of a bottle",
    "a photo of a mammal", "a photo of a plant", "a blank wall",
]
ALL_PROMPTS = FISH_PROMPTS + NONFISH_PROMPTS


def _as_tensor(out) -> torch.Tensor:
    """transformers <5 returns a tensor; >=5 returns an output object with pooler_output."""
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    return pooled if pooled is not None else out[0]


class FishGate:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL_ID)

        self.probe, self.threshold, self.mode = None, ZERO_SHOT_THRESHOLD, "zero-shot"
        if PROBE_PATH.exists():
            with open(PROBE_PATH, "rb") as f:
                saved = pickle.load(f)
            self.probe, self.threshold, self.mode = saved["clf"], saved["threshold"], "probe"

        with torch.no_grad():
            t = self.processor(text=ALL_PROMPTS, return_tensors="pt", padding=True).to(self.device)
            txt = _as_tensor(self.model.get_text_features(**t))
            self.text_emb = txt / txt.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def embed(self, images: list) -> np.ndarray:
        """List of PIL images -> L2-normalised CLIP embeddings, shape (n, 512)."""
        inp = self.processor(images=images, return_tensors="pt").to(self.device)
        emb = _as_tensor(self.model.get_image_features(**inp))
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy()

    @torch.no_grad()
    def zero_shot_prob(self, img: Image.Image) -> float:
        emb = torch.from_numpy(self.embed([img])).to(self.device)
        logits = self.model.logit_scale.exp() * emb @ self.text_emb.T
        p = logits.softmax(dim=-1)[0]
        return p[: len(FISH_PROMPTS)].sum().item()

    def fish_score(self, img: Image.Image) -> float:
        """Probability-like score that the image contains a fish (0..1)."""
        if self.probe is not None:
            return float(self.probe.predict_proba(self.embed([img]))[0, 1])
        return self.zero_shot_prob(img)

    def is_fish(self, img: Image.Image) -> bool:
        return self.fish_score(img) >= self.threshold