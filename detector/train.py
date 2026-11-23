
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent

# Check potential dataset config locations
CANDIDATE_DATA_PATHS = [
    ROOT / "dataset" / "data_local.yaml",
    ROOT / "dataset" / "data.yaml",
    REPO_ROOT / "yolo_open_images" / "data.yaml",
    REPO_ROOT / "yolo_open_images" / "data_local.yaml",
]
DATA_PATH = next((p for p in CANDIDATE_DATA_PATHS if p.exists()), CANDIDATE_DATA_PATHS[0])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset config not found: {DATA_PATH}")

    print("=" * 50)
    print("YOLOv8n SCRATCH TRAINING - NEW DATASET")
    print("=" * 50)

    print(f"Dataset: {DATA_PATH}")
    print("Initializing YOLOv8n from scratch...")

    # Architecture only; no pretrained weights
    model = YOLO("yolov8n.yaml")

    results = model.train(
        data=str(DATA_PATH),
        epochs=200,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,

        pretrained=False,
        patience=40,

        project=str(ROOT / "runs"),
        name="train_yolov8n_scratch",
        exist_ok=False,

        seed=42,
        amp=False,

        plots=True,
        save=True,
        save_period=10,
        verbose=True
    )

    print("\nTraining completed!")
    print(f"Results directory: {ROOT / 'runs' / 'train_yolov8n_scratch'}")
    print(f"Best model: {ROOT / 'runs' / 'train_yolov8n_scratch' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
