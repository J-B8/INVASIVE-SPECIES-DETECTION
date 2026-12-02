import torch, torch.nn as nn
from torchvision import models, transforms, datasets
from PIL import Image
import matplotlib.pyplot as plt

# ---- EDIT THESE TWO ----
CKPT     = r"C:\Users\Earl John Flores\Desktop\freshwater-fish-classifier\classifier\models\fish_classifier.pth"   # your saved checkpoint
TEST_DIR = r"C:\Users\Earl John Flores\Desktop\freshwater-fish-classifier\FishImgDataset_clean\test"
# ------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
test_ds = datasets.ImageFolder(TEST_DIR)
class_names = test_ds.classes
assert len(class_names) == 31, f"expected 31 classes, got {len(class_names)}"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

ck = torch.load(CKPT, map_location=device, weights_only=False)
if isinstance(ck, nn.Module):
    model = ck
else:
    model = models.efficientnet_b0()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 31)
    for k in ("model_state_dict", "state_dict", "model"):
        if isinstance(ck, dict) and k in ck:
            ck = ck[k]; break
    model.load_state_dict(ck)
model.to(device).eval()

wrong = []
with torch.no_grad():
    for path, label in test_ds.samples:
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        conf, pred = torch.softmax(model(x), 1)[0].max(0)
        if pred.item() != label:
            wrong.append((path, class_names[label], class_names[pred.item()], conf.item()))

print(len(wrong), "wrong in total")          # should be 89
tb = [w for w in wrong if w[1] == "Tenpounder" and w[2] == "Bangus"]
print(len(tb), "Tenpounder -> Bangus")       # should be 9

path, true, pred, conf = tb[0]               # try tb[1], tb[2]... to pick the clearest photo
print(path)
plt.figure(figsize=(6, 4.5))
plt.imshow(Image.open(path)); plt.axis("off")
plt.title(f"True: {true}  |  Predicted: {pred} ({conf:.0%})")
plt.savefig("wrong_prediction.png", dpi=200, bbox_inches="tight")
plt.show()