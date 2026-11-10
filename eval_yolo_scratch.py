from pathlib import Path
from ultralytics import YOLO


def main():
    model_path = Path(
        "runs/yolo_training/fish_yolov8n_scratch_retry/weights/best.pt"
    )
    data_path = Path("yolo_open_images/data.yaml")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    print(f"Loading scratch-trained model: {model_path}")

    model = YOLO(str(model_path))

    print("Evaluating on the held-out test split...")

    metrics = model.val(
        data=str(data_path),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        plots=True,
        project="runs/yolo_evaluation",
        name="scratch_retry_test",
        exist_ok=False
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP@50:     {metrics.box.map50:.4f}")
    print(f"mAP@50-95:  {metrics.box.map:.4f}")

    print("\nEvaluation files saved in:")
    print("runs/yolo_evaluation/scratch_retry_test")


if __name__ == "__main__":
    main()
