
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "data_local.yaml"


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
