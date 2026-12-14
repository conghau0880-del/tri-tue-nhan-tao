"""Additional evidence for a no-helmet alert at a high confidence threshold."""
import hashlib
import json
from math import exp, isfinite, log

from algorithm import Detection, area, associate, center, filter_detections, iou, rider_on_bike

VERIFICATION_THRESHOLD = .60
PROPOSAL_THRESHOLD = .15
FEATURE_COUNT = 17
GEOMETRY_THRESHOLD = .55
STRICT_GEOMETRY_THRESHOLD = .65


def crop_head(image, box, pad=.18):
    import cv2

    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    patch = image[max(0, int(y1-dy)):min(height, int(y2+dy)+1),
                  max(0, int(x1-dx)):min(width, int(x2+dx)+1)]
    if not patch.size:
        return None
    return cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)


def load_verifier(weights, imgsz):
    path = weights.with_name("head_verifier.json")
    crop = weights.with_name("head_crop.pt")
    if not path.is_file() or not crop.is_file():
        return None, None
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
        if (model["imgsz"] != imgsz or model["weights_sha256"] != hashlib.sha256(weights.read_bytes()).hexdigest()
                or model["crop_sha256"] != hashlib.sha256(crop.read_bytes()).hexdigest()):
            return None, None
        if not all(len(model[key]) == FEATURE_COUNT and all(map(isfinite, model[key]))
                   for key in ("weights", "means", "scales")):
            return None, None
        if not isfinite(model["intercept"]) or any(scale <= 0 for scale in model["scales"]):
            return None, None
        import torch

        with crop.open('rb') as handle:
            classifier = torch.jit.load(handle, map_location='cpu').eval()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None, None
    return model, classifier


def proposals(detector, frame, thresholds, predict=None):
    floor = min(PROPOSAL_THRESHOLD, thresholds["rider_bike"], thresholds["helmet"])
    detections = filter_detections((predict or detector.predict)(frame, conf=floor),
                                   thresholds, no_helmet_proposal=True)
    return detections, associate(detections)


def supporting_views(detector, frame, thresholds):
    width = frame.shape[1]
    floor = min(PROPOSAL_THRESHOLD, thresholds["rider_bike"], thresholds["helmet"])
    flipped = filter_detections(detector.predict(frame[:, ::-1].copy(), conf=floor),
                                thresholds, no_helmet_proposal=True)
    flipped = [Detection(d.label, (width - d.box[2], d.box[1], width - d.box[0], d.box[3]), d.confidence)
               for d in flipped]
    zoomed = filter_detections(detector.predict(frame, conf=floor, imgsz=640),
                               thresholds, no_helmet_proposal=True)
    return [(items, associate(items)) for items in (flipped, zoomed)]


def alert_features(detector, frame, detections, observations, classifier, views=None):
    candidates = [(obs, crop_head(frame, obs.head_box)) for obs in observations
                  if obs.status == "no_helmet" and obs.head_box is not None]
    candidates = [(obs, patch) for obs, patch in candidates if patch is not None]
    if not candidates:
        return
    height, width = frame.shape[:2]
    if views is None:
        views = supporting_views(detector, frame)
    import numpy as np
    import torch

    patches = [patch for _, patch in candidates]
    with torch.inference_mode():
        tensor = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float() / 255
        crop_scores = classifier(tensor).flatten().sigmoid().tolist()
    rider_scores = {d.box: d.confidence for d in detections if d.label == "rider"}
    bikes = [d for d in detections if d.label == "bike"]
    for (obs, _), crop_score in zip(candidates, crop_scores, strict=True):
        head, body = obs.head_box, obs.box
        bx, _ = center(body)
        hx, hy = center(head)
        bw, bh = body[2] - body[0], body[3] - body[1]
        bike_score = max((bike.confidence for bike in bikes if rider_on_bike(body, bike.box)), default=0.0)
        features = [obs.confidence, rider_scores[body], bike_score,
                    log(max(area(head) / (width * height), 1e-7)), area(head) / area(body),
                    abs(hx - bx) / bw, abs((hy - body[1]) / bh - .18),
                    max((iou(head, d.box) * d.confidence for d in detections if d.label == "helmet"), default=0.0)]
        for items, other in views:
            supports = [(iou(head, item.head_box), iou(body, item.box), item.confidence)
                        for item in other if item.status == "no_helmet" and item.head_box is not None]
            overlap, body_overlap, score = max(supports, default=(0.0, 0.0, 0.0))
            if overlap < .30:
                overlap = body_overlap = score = 0.0
            opposing = max((iou(head, d.box) * d.confidence for d in items if d.label == "helmet"), default=0.0)
            features.extend((overlap, body_overlap, score, opposing))
        yield obs, [*features, crop_score]


def verification_score(features, model):
    value = model["intercept"] + sum(weight * ((feature - mean) / scale)
                                     for weight, feature, mean, scale in zip(
                                         model["weights"], features, model["means"], model["scales"], strict=True))
    return 1 / (1 + exp(-max(-50, min(50, value))))


def verified_riders(detector, frame, thresholds, predict=None):
    threshold = thresholds["no_helmet"]
    detections, riders = proposals(detector, frame, thresholds, predict=predict)
    views = [(detections, riders), *supporting_views(detector, frame, thresholds)]
    candidates = []
    for index, (raw, observations) in enumerate(views):
        others = views[:index] + views[index + 1:]
        for rider, features in alert_features(detector, frame, raw, observations, detector.head_classifier, others):
            if features[-1] >= threshold:
                # The auxiliary views can miss a small rider entirely. Keep a
                # strong primary-view head result when its head/body/bike boxes
                # are locally consistent and no helmet overlaps that head.
                direct = (index == 0 and features[-1] >= max(.90, threshold)
                          and features[0] >= .30 and features[1] >= .25 and features[2] >= .50
                          and .03 <= features[4] <= .40 and features[5] <= .25
                          and features[6] <= .20 and features[7] < .10)
                candidates.append((index, rider, features[-1],
                                   verification_score(features, detector.head_verifier), direct))
    accepted = consensus_alerts(candidates, threshold)
    def covered(rider):
        for alert in accepted:
            if rider.head_box is None:
                if iou(rider.box, alert.box) >= .65:
                    return True
            elif iou(rider.head_box, alert.head_box) >= .40:
                return True
        return False
    riders = [rider for rider in riders if not covered(rider)]
    for rider in riders:
        if rider.status == "no_helmet":
            rider.status = "unknown"
    return detections, sorted(accepted + riders, key=lambda rider: (center(rider.box)[0],
                                                                    center(rider.box)[1]))


def consensus_alerts(candidates, threshold):
    """Rank corresponding rider/head pairs, counting each image view once."""
    ranked = []
    alignment = STRICT_GEOMETRY_THRESHOLD if threshold >= .80 else GEOMETRY_THRESHOLD
    for index, rider, confidence, geometry, direct in candidates:
        if geometry < .35 and not direct:
            continue
        agreement = {}
        for view, other, _, score, _ in candidates:
            if view == index or score < .35 or iou(rider.box, other.box) < .60:
                continue
            overlap = iou(rider.head_box, other.head_box)
            if overlap >= .60:
                agreement[view] = max(agreement.get(view, (0, 0)), (overlap, score))
        strong_pair = geometry >= alignment and any(score >= alignment for _, score in agreement.values())
        if direct or len(agreement) == 2 or strong_pair or (index == 0 and geometry >= alignment):
            ranked.append((sum(overlap for overlap, _ in agreement.values()), rider, confidence))
    accepted = []
    for _, rider, confidence in sorted(ranked, key=lambda row: row[0], reverse=True):
        if all(iou(rider.head_box, other.head_box) < .40 and
               iou(rider.box, other.box) < .50 for other in accepted):
            rider.verification_confidence = confidence
            accepted.append(rider)
    return accepted


def verified_alert(features, model, threshold):
    alignment = STRICT_GEOMETRY_THRESHOLD if threshold >= .80 else GEOMETRY_THRESHOLD
    return features[-1] >= threshold and verification_score(features, model) >= alignment
