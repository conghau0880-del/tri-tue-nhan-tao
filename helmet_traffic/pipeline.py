import csv
from datetime import datetime
import json
from pathlib import Path
import threading

from algorithm import EvidenceTracker, associate, filter_detections
from head_verification import VERIFICATION_THRESHOLD, verified_riders

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
BASE = Path(__file__).resolve().parent


def read_image(path):
    import cv2
    import numpy as np
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path, frame):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, frame)
    if not ok:
        raise OSError("Cannot encode image: " + str(path))
    data.tofile(str(path))


def draw(frame, box, status, text, label_below=False):
    import cv2
    color = {"no_helmet": (40, 40, 230), "helmet": (70, 180, 30),
             "rider": (225, 115, 20), "unmatched": (115, 115, 115)}.get(status, (115, 115, 115))
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    if not text:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = .46
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(0, min(x1, frame.shape[1] - width - 6))
    label_y = y2 + 2 if label_below else y1 - height - baseline - 5
    top = min(max(0, label_y), max(0, frame.shape[0] - height - baseline - 5))
    cv2.rectangle(frame, (x, top), (x + width + 6, top + height + baseline + 4), color, -1)
    cv2.putText(frame, text, (x + 3, top + height + 2), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_rider(frame, rider, label):
    if rider.status == "unknown":
        draw(frame, rider.box, "rider", label, label_below=True)
        return
    rule = rider.decision_source == "dark_head_rule"
    confidence = rider.verification_confidence if rider.verification_confidence is not None else rider.confidence
    score = "" if rule else f"{confidence:.1%}"
    if rider.head_box is None:
        draw(frame, rider.box, rider.status, f"{label} {score}".strip(), label_below=True)
        return
    draw(frame, rider.box, "rider", label, label_below=True)
    draw(frame, rider.head_box, rider.status, score)


def dark_head_score(frame, rider):
    """Return dark-pixel share in the likely head area, not a model probability."""
    import cv2
    x1, y1, x2, y2 = rider.head_box or rider.box
    if rider.head_box is None:
        y2 = y1 + .30 * (y2 - y1)
    x1, x2 = max(0, int(x1)), min(frame.shape[1], int(x2))
    y1, y2 = max(0, int(y1)), min(frame.shape[0], int(y2))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return 0.0, None
    value = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)[:, :, 2]
    top = value[:max(1, value.shape[0] // 2)]
    halves = (top[:, :max(1, top.shape[1] // 2)], top[:, top.shape[1] // 2:])
    score = max(float((half < 95).mean()) for half in halves if half.size)
    return score, (x1, y1, x2, y2)


def flag_ambiguous_dark_heads(frame, riders):
    """Apply the requested aggressive rule only to riders paired with a bike."""
    for rider in riders:
        if rider.status != "unknown":
            continue
        score, box = dark_head_score(frame, rider)
        if box is not None and score >= .25:
            rider.status = "no_helmet"
            rider.confidence = score  # Evidence weight; never report as model confidence.
            rider.decision_source = "dark_head_rule"
            rider.dark_ratio = score
            rider.head_box = box
    return riders


def confidence_thresholds(config):
    default = config["confidence"]
    return config.get("confidence_thresholds") or {
        "rider_bike": default, "no_helmet": default, "helmet": default}


def analyze_frame(detector, frame, thresholds, allow_dark_rule=False, still=False):
    predict = getattr(detector, "predict_still", detector.predict) if still else detector.predict
    if thresholds["no_helmet"] >= VERIFICATION_THRESHOLD and getattr(detector, "head_verifier", None) is not None:
        return verified_riders(detector, frame, thresholds, predict=predict)
    floor = min(threshold - (.005 if threshold < VERIFICATION_THRESHOLD else 0)
                for threshold in thresholds.values())
    detections = filter_detections(predict(frame, conf=max(.01, floor)), thresholds)
    riders = associate(detections)
    if allow_dark_rule and thresholds["no_helmet"] < VERIFICATION_THRESHOLD:
        flag_ambiguous_dark_heads(frame, riders)
    return detections, riders


def process_folder(config, log=print, stop=None, detector=None):
    import cv2
    from detector import Detector
    stop = stop or threading.Event()
    source = Path(config["source"]).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("Thư mục đầu vào không tồn tại: " + str(source))
    output_root = Path(config["output"]).resolve()
    if source == output_root:
        raise ValueError("Thư mục kết quả phải khác thư mục đầu vào.")
    files = sorted(p for p in source.rglob("*") if p.is_file()
                   and p.suffix.lower() in IMAGES | VIDEOS and not p.is_relative_to(output_root))
    if not files:
        raise ValueError("Thư mục chưa có ảnh/video được hỗ trợ. Hãy thêm JPG, PNG, MP4 hoặc AVI rồi chạy lại.")
    if detector is None:
        detector = Detector(config["weights"], config["confidence"], config["imgsz"], config["device"])
    run_dir = output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    thresholds = confidence_thresholds(config)
    summary = {"images_processed": 0, "videos_processed": 0, "videos_partial": 0,
               "image_no_helmet_candidates": 0, "video_confirmed_track_events": 0,
               "confidence_thresholds": thresholds,
               "head_verification": thresholds["no_helmet"] >= VERIFICATION_THRESHOLD
               and getattr(detector, "head_verifier", None) is not None,
               "image_details": {}, "errors": [], "cancelled": False}
    with (run_dir / "events.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "kind", "frame", "seconds", "track_id", "decision",
                                              "score", "evidence", "original_evidence", "annotated_evidence",
                                              "model_confidence", "rider_number", "verification_confidence",
                                              "decision_source", "dark_ratio"])
        writer.writeheader()
        for number, path in enumerate(files, 1):
            if stop.is_set():
                break
            relative = path.relative_to(source)
            log(f"[{number}/{len(files)}] {relative}")
            # Keep extension in directory name, avoiding a.jpg/a.png or a.mp4 collisions.
            target = run_dir / "media" / relative.parent / path.name
            target.mkdir(parents=True)
            try:
                if path.suffix.lower() in IMAGES:
                    image = read_image(path)
                    if image is None:
                        raise ValueError("Không đọc được ảnh")
                    marked = image.copy()
                    detections, observations = analyze_frame(
                        detector, image, thresholds, config.get("dark_head_rule", False), still=True)
                    details = {"helmet": 0, "no_helmet": 0, "unknown": 0, "unmatched": 0}
                    for index, obs in enumerate(observations, 1):
                        draw_rider(marked, obs, f"#{index}")
                        details[obs.status] += 1
                    # At strict helmet thresholds, keep the independently
                    # detected motorcycles visible alongside rider boxes.
                    if thresholds['no_helmet'] >= .80 and observations:
                        for detection in detections:
                            if detection.label == 'bike':
                                draw(marked, detection.box, 'unmatched', 'XE MAY')
                    if not observations:
                        labels = {"bike": "XE MAY", "helmet": "MU BAO HIEM", "rider": "NGUOI"}
                        for detection in detections:
                            if detection.label in labels:
                                draw(marked, detection.box, "unmatched", labels[detection.label])
                                details["unmatched"] += 1
                    annotated = target / "annotated.jpg"
                    save_image(annotated, marked)
                    alerts = [(index, obs) for index, obs in enumerate(observations, 1)
                              if obs.status == "no_helmet"]
                    if alerts:
                        original = target / "original.jpg"
                        save_image(original, image)
                        original_path = str(original.relative_to(run_dir))
                        annotated_path = str(annotated.relative_to(run_dir))
                        for index, obs in alerts:
                            writer.writerow(dict(source=str(relative), kind="image", frame=0, seconds=0,
                                                 track_id="", decision="candidate_no_helmet", score=obs.confidence,
                                                 evidence=original_path, original_evidence=original_path,
                                                 annotated_evidence=annotated_path,
                                                 model_confidence=obs.confidence if obs.decision_source == "model" else "",
                                                 rider_number=index,
                                                 verification_confidence=obs.verification_confidence,
                                                 decision_source=obs.decision_source, dark_ratio=obs.dark_ratio))
                            summary["image_no_helmet_candidates"] += 1
                    summary["images_processed"] += 1
                    summary["image_details"][str(relative)] = details
                else:
                    process_video(path, relative, target, run_dir, detector, config, writer, summary, stop, log)
                f.flush()
            except Exception as exc:
                message = f"{relative}: {type(exc).__name__}: {exc}"
                summary["errors"].append(message)
                log("Lỗi: " + message)
    summary["cancelled"] = stop.is_set()
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("Kết quả: " + str(run_dir))
    return run_dir, summary


def process_video(path, relative, target, run_dir, detector, config, writer, summary, stop, log):
    import cv2
    import math
    capture = cv2.VideoCapture(str(path))
    output = None
    frame_index = 0
    try:
        if not capture.isOpened():
            raise ValueError("Không mở được video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        tracker = EvidenceTracker(**{k: config[k] for k in ("window", "min_evidence", "violation_ratio", "max_missed")})
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok:
                break
            if output is None:
                height, width = frame.shape[:2]
                output = cv2.VideoWriter(str(target / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not output.isOpened():
                    raise OSError("Không khởi tạo được bộ ghi video MP4")
            _, riders = analyze_frame(detector, frame, confidence_thresholds(config),
                                      config.get("dark_head_rule", False))
            tracks, events = tracker.update(riders)
            marked = frame.copy()
            for track in tracks:
                draw_rider(marked, track, f"ID {track.id}")
            if events:
                original = target / f"frame_{frame_index}_original.jpg"
                annotated = target / f"frame_{frame_index}_annotated.jpg"
                save_image(original, frame)
                save_image(annotated, marked)
                original_path = str(original.relative_to(run_dir))
                annotated_path = str(annotated.relative_to(run_dir))
                for track in events:
                    writer.writerow(dict(source=str(relative), kind="video", frame=frame_index,
                                         seconds=round(frame_index/fps, 3), track_id=track.id,
                                         decision="confirmed_no_helmet", score=round(track.ratio, 4),
                                         evidence=annotated_path, original_evidence=original_path,
                                         annotated_evidence=annotated_path,
                                         model_confidence=track.confidence if track.decision_source == "model" else "",
                                         verification_confidence=track.verification_confidence,
                                         decision_source=track.decision_source, dark_ratio=track.dark_ratio))
                    summary["video_confirmed_track_events"] += 1
            output.write(marked)
            frame_index += 1
            if frame_index % 100 == 0:
                log(f"  {frame_index} khung hình ({frame_index/fps:.1f} giây video)")
        if frame_index == 0 and not stop.is_set():
            raise ValueError("Video không có khung hình đọc được")
        if stop.is_set():
            summary["videos_partial"] += 1
        else:
            expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if expected > 0 and frame_index < expected - 2:
                raise ValueError(f"Video kết thúc đọc sớm: {frame_index}/{int(expected)} frames; kết quả là bản một phần")
            summary["videos_processed"] += 1
    finally:
        capture.release()
        if output is not None:
            output.release()


def load_config():
    config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    for key in ("weights", "output"):
        p = Path(config[key])
        config[key] = str(p if p.is_absolute() else BASE / p)
    return config


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source")
    parser.add_argument("--weights")
    parser.add_argument("--device")
    args = parser.parse_args()
    cfg = load_config()
    for key in ("source", "weights", "device"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    run, result = process_folder(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))
