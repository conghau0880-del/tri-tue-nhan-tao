import argparse
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="Train and evaluate helmet traffic detector")
    p.add_argument("--data", default=str(BASE / "datasets/traffic_yolo_diverse474_20261213/data.yaml"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu", help="cpu or 0 for NVIDIA GPU")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    p.add_argument("--optimizer", default="auto", help="auto, AdamW, SGD, ...")
    p.add_argument("--name", default="helmet", help="Training run name")
    p.add_argument("--promote", action="store_true", help="Copy the best checkpoint to models/best.pt")
    p.add_argument("--evaluate", action="store_true", help="Evaluate models/best.pt on test split only")
    args = p.parse_args()
    if not Path(args.data).is_file():
        p.error("Chưa có dữ liệu. Chạy python prepare_dataset.py trước.")
    from ultralytics import YOLO
    if args.evaluate:
        model = YOLO(str(BASE / "models/best.pt"))
        metrics = model.val(data=str(Path(args.data).resolve()), split="test", device=args.device,
                            project=str(BASE / "training"), name="test", plots=True)
        print(metrics.results_dict)
        return
    model = YOLO(args.model)
    result = model.train(data=str(Path(args.data).resolve()), epochs=args.epochs,
                         imgsz=args.imgsz, batch=args.batch, device=args.device,
                         workers=0, seed=42, deterministic=True, patience=15,
                         lr0=args.lr0, optimizer=args.optimizer,
                         project=str(BASE / "training"), name=args.name, exist_ok=False)
    best = Path(result.save_dir) / "weights/best.pt"
    if args.promote:
        (BASE / "models").mkdir(exist_ok=True)
        shutil.copy2(best, BASE / "models/best.pt")
        print("Saved model:", BASE / "models/best.pt")
    else:
        print("Candidate checkpoint:", best)


if __name__ == "__main__":
    main()
