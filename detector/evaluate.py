
from pathlib import Path
import json

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent

MODEL_PATH = (
    ROOT / "runs" / "train_yolov8n_scratch" /
    "weights" / "best.pt"
)

CANDIDATE_DATA_PATHS = [
    ROOT / "dataset" / "data.yaml",
    ROOT / "dataset" / "data_local.yaml",
    REPO_ROOT / "yolo_open_images" / "data.yaml",
    REPO_ROOT / "yolo_open_images" / "data_local.yaml",
]
DATA_PATH = next((p for p in CANDIDATE_DATA_PATHS if p.exists()), CANDIDATE_DATA_PATHS[0])
OUTPUT_DIR = ROOT / "evaluation"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset config not found: {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("YOLOv8n FINAL TEST EVALUATION")
    print("=" * 50)
    print(f"Model: {MODEL_PATH}")
    print(f"Dataset: {DATA_PATH}")

    model = YOLO(str(MODEL_PATH))

    metrics = model.val(
        data=str(DATA_PATH),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR),
        name="final_test_evaluation",
        exist_ok=False
    )

    results = {
        "model": str(MODEL_PATH),
        "dataset": str(DATA_PATH),
        "split": "test",
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map)
    }

    evaluation_folder = OUTPUT_DIR / "final_test_evaluation"

    json_path = evaluation_folder / "evaluation_results.json"
    txt_path = evaluation_folder / "metrics.txt"

    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    with open(txt_path, "w") as f:
        f.write("YOLOv8n FINAL TEST EVALUATION\n")
        f.write("=" * 40 + "\n")
        f.write(f"Precision:  {results['precision']:.4f}\n")
        f.write(f"Recall:     {results['recall']:.4f}\n")
        f.write(f"mAP50:      {results['mAP50']:.4f}\n")
        f.write(f"mAP50-95:   {results['mAP50_95']:.4f}\n")

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Precision:  {results['precision']:.4f}")
    print(f"Recall:     {results['recall']:.4f}")
    print(f"mAP@50:     {results['mAP50']:.4f}")
    print(f"mAP@50-95:  {results['mAP50_95']:.4f}")

    print(f"\nReports saved in: {evaluation_folder}")


if __name__ == "__main__":
    main()
