"""Inference wrapper used by app.py (and usable from the command line).

    python predict.py path/to/fish.jpg
"""
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

import config
import torch.nn as nn
from torchvision import models


def build_model(model_name: str, n_classes: int, pretrained: bool = False):
    """EfficientNet-B0 with the same head used in train_classifier.py."""
    if model_name != "efficientnet_b0":
        raise ValueError(f"Unsupported model: {model_name}")
    m = models.efficientnet_b0(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, n_classes))
    return m


from utils import get_device, is_invasive


class FishClassifier:
    def __init__(self, ckpt_path: Path = config.MODEL_PATH, device=None):
        self.device = device or get_device()
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.class_names = ckpt["classes"] if "classes" in ckpt else ckpt["class_names"]
        self.model_name = ckpt["model_name"]
        self.val_acc = ckpt.get("val_acc")
        img_size = ckpt.get("img_size", config.IMG_SIZE)

        self.model = build_model(self.model_name, len(self.class_names), pretrained=False)
        self.model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt["model_state"])
        self.model.to(self.device).eval()

        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = config.TOP_K,
                threshold: float = config.CONFIDENCE_THRESHOLD) -> dict:
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        conf, idx = probs.topk(min(top_k, len(self.class_names)))
        top = [{"species": self.class_names[i], "confidence": float(c),
                "invasive": is_invasive(self.class_names[i])}
               for c, i in zip(conf.tolist(), idx.tolist())]

        best = top[0]
        if best["species"] == "not_fish":
            status = "not_fish"
        elif best["confidence"] < threshold:
            status = "uncertain"
        elif best["invasive"]:
            status = "invasive"
        else:
            status = "not_listed_invasive"
        return {"prediction": best["species"], "confidence": best["confidence"],
                "invasive": best["invasive"], "status": status, "top_k": top}

    def predict_batch(self, images: list, top_k=3, threshold=0.5):
        """
        Process a list of cropped PIL Images in a single forward pass.
        Returns a list of result dictionaries.
        """
        if not images:
            return []

        # 1. Apply Torchvision transforms to all images and stack into a single Batch Tensor (N, C, H, W)
        tensors = [self.tf(img) for img in images]
        batch_tensor = torch.stack(tensors).to(self.device)

        # 2. Run single forward pass on the GPU/CPU for all fish
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(batch_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)

        # 3. Format the batch results back into your existing dictionary structure
        results = []
        for i in range(len(images)):
            probs = probabilities[i]
            conf, pred_idx = torch.max(probs, dim=0)
            
            # Format top-K
            top_probs, top_indices = torch.topk(probs, max(top_k, 3))
            top_preds = []
            for p, idx in zip(top_probs, top_indices):
                species_name = self.class_names[idx.item()]
                top_preds.append({
                    "species": species_name,
                    "confidence": p.item(),
                    "invasive": is_invasive(species_name)
                })

            best_species = self.class_names[pred_idx.item()]
            is_inv = is_invasive(best_species)

            # Determine status threshold
            if conf.item() < threshold:
                status = "uncertain"
            else:
                status = "invasive" if is_inv else "ok"

            results.append({
                "status": status,
                "prediction": best_species,
                "confidence": conf.item(),
                "top_k": top_preds
            })

        return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py <image_path>")
    clf = FishClassifier()
    res = clf.predict(Image.open(sys.argv[1]))
    print(f"Prediction: {res['prediction']} ({res['confidence']:.1%}) -> {res['status']}")
    for t in res["top_k"]:
        print(f"  {t['species']:<25} {t['confidence']:.1%}  {'[INVASIVE]' if t['invasive'] else ''}")
