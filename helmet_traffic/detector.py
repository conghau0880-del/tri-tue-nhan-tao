from pathlib import Path
from algorithm import Detection, iou
from head_verification import load_verifier


def canonical(name):
    value = str(name).lower().replace("_", "").replace("-", "").replace(" ", "")
    return {"rider": "rider", "bike": "bike", "motorcycle": "bike",
            "helmeton": "helmet", "helmet": "helmet", "nohelmet": "no_helmet"}.get(value)


class Detector:
    def __init__(self, weights, confidence=.35, imgsz=640, device="cpu"):
        if not Path(weights).is_file():
            raise FileNotFoundError("Chưa có models/best.pt. Hãy tải dữ liệu và chạy train.py trước.")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        names = self.model.names
        self.labels = {int(k): canonical(v) for k, v in names.items()}
        required = {"rider", "bike", "helmet", "no_helmet"}
        if not required.issubset(set(self.labels.values())):
            raise ValueError("Mô hình phải có đủ 4 nhãn rider, bike, helmet, no_helmet. "
                             "Không dùng mô hình COCO mặc định hoặc mô hình mũ công trường.")
        self.kwargs = dict(conf=confidence, imgsz=imgsz, device=device, verbose=False)
        self.head_verifier, self.head_classifier = load_verifier(Path(weights), imgsz)

    def predict(self, image, **overrides):
        result = self.model.predict(image, **(self.kwargs | overrides))[0]
        return [Detection(self.labels[int(cls)], tuple(map(float, box)), float(conf))
                for box, cls, conf in zip(result.boxes.xyxy.cpu().tolist(),
                                          result.boxes.cls.cpu().tolist(),
                                          result.boxes.conf.cpu().tolist())
                if self.labels.get(int(cls))]

    def predict_still(self, image, **overrides):
        """Keep full-scene context and look for smaller objects in four overlapping views."""
        detections = self.predict(image, **overrides)
        height, width = image.shape[:2]
        if min(height, width) < 96:
            return detections
        tile_w, tile_h = round(width * .65), round(height * .65)
        for top in (0, height - tile_h):
            for left in (0, width - tile_w):
                crop = image[top:top + tile_h, left:left + tile_w]
                for d in self.predict(crop, **overrides):
                    x1, y1, x2, y2 = d.box
                    # Tiles recover distant objects. Large boxes predicted from
                    # partial bodies lack the context available in the full view.
                    if (x2-x1) > tile_w*.45 or (y2-y1) > tile_h*.45:
                        continue
                    if ((left and x1 <= 2) or (top and y1 <= 2)
                            or (left + tile_w < width and x2 >= tile_w - 2)
                            or (top + tile_h < height and y2 >= tile_h - 2)):
                        continue
                    detections.append(Detection(d.label, (x1 + left, y1 + top, x2 + left, y2 + top), d.confidence))
        kept = []
        for d in sorted(detections, key=lambda item: item.confidence, reverse=True):
            if not any(k.label == d.label and iou(k.box, d.box) >= .55 for k in kept):
                kept.append(d)
        return kept
