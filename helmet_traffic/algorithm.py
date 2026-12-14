"""Geometry association and temporal evidence, implemented without a tracking library.

YOLO supplies boxes; this module supplies the project-specific decision algorithm.
Labels must be rider, bike, helmet, no_helmet. Image rules may flag an
ambiguous dark head, with the decision source recorded separately.
"""
from collections import deque
from dataclasses import dataclass, field
from math import hypot


@dataclass
class Detection:
    label: str
    box: tuple[float, float, float, float]
    confidence: float


def filter_detections(detections, thresholds, no_helmet_proposal=False):
    """Apply the demo's three independent class thresholds before association."""
    groups = {"rider": "rider_bike", "bike": "rider_bike",
              "no_helmet": "no_helmet", "helmet": "helmet"}
    return [d for d in detections if d.label in groups and
            (no_helmet_proposal and d.label == "no_helmet" or
             d.confidence >= thresholds[groups[d.label]])]


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]),
                 min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = intersection(a, b)
    return inter / max(1e-9, area(a) + area(b) - inter)


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def rider_on_bike(rider, bike):
    # A rider must overlap the motorcycle horizontally and reach its upper area.
    rw, rh = rider[2] - rider[0], rider[3] - rider[1]
    bw, bh = bike[2] - bike[0], bike[3] - bike[1]
    if min(rw, rh, bw, bh) <= 0:
        return False
    overlap_x = max(0, min(rider[2], bike[2]) - max(rider[0], bike[0]))
    bottom = rider[3]
    return (overlap_x / min(rw, bw) >= .3
            and rider[1] < bike[1] + .65 * bh
            and bike[1] - .35 * bh <= bottom <= bike[3] + .3 * bh)


@dataclass
class Observation:
    box: tuple
    status: str = "unknown"
    confidence: float = 0.0
    head_box: tuple | None = None
    verification_confidence: float | None = None
    decision_source: str = "model"
    dark_ratio: float | None = None


def associate(detections):
    # YOLO may return two overlapping rider boxes for the same person. Remove
    # duplicates before assigning heads, otherwise one head can label the
    # stronger box while another head wrongly labels its duplicate.
    riders = []
    for candidate in sorted((d for d in detections if d.label == "rider"),
                            key=lambda d: d.confidence, reverse=True):
        # Crowded riders frequently overlap; suppress only near-duplicate boxes.
        if all(iou(candidate.box, kept.box) < .45 for kept in riders):
            riders.append(candidate)
    riders.sort(key=lambda d: (center(d.box)[0], center(d.box)[1]))
    bikes = [d for d in detections if d.label == "bike"]
    observations = [Observation(d.box) for d in riders
                    if any(rider_on_bike(d.box, b.box) for b in bikes)]
    # Greedy one-to-one assignment: a head/helmet box cannot label two riders.
    candidates = []
    heads = []
    for head in sorted((d for d in detections if d.label in ("helmet", "no_helmet")),
                       key=lambda d: d.confidence, reverse=True):
        if all(intersection(head.box, other.box) < .65 * min(area(head.box), area(other.box))
               for other in heads):
            heads.append(head)
    for ri, obs in enumerate(observations):
        r = obs.box
        for hi, head in enumerate(heads):
            if head.label not in ("helmet", "no_helmet"):
                continue
            h = head.box
            cx, cy = center(h)
            # Permit full-rider 'Helmet_On' annotations as well as head boxes.
            coverage = intersection(r, h) / max(1e-9, min(area(r), area(h)))
            near_head = (r[0] - .1 * (r[2]-r[0]) <= cx <= r[2] + .1 * (r[2]-r[0])
                         and r[1] - .15 * (r[3]-r[1]) <= cy <= r[1] + .48 * (r[3]-r[1]))
            full_rider = head.label == "helmet" and iou(r, h) >= .55
            rw, rh = r[2] - r[0], r[3] - r[1]
            localized = near_head and h[2]-h[0] <= .95*rw and h[3]-h[1] <= .55*rh
            if coverage >= .5 and (localized or full_rider):
                # In crowded scenes, overlap alone often ties for adjacent people.
                dx = abs(cx - (r[0] + .5*rw)) / max(1, rw)
                dy = abs(cy - (r[1] + .18*rh)) / max(1, rh)
                alignment = 1 / (1 + dx + dy) if localized else .6
                candidates.append((coverage * head.confidence * alignment, ri, hi, localized))
    used_riders, used_heads = set(), set()
    for _, ri, hi, localized_head in sorted(candidates, reverse=True):
        if ri not in used_riders and hi not in used_heads:
            detection = heads[hi]
            observations[ri].status = detection.label
            observations[ri].confidence = detection.confidence
            if localized_head:
                observations[ri].head_box = detection.box
            used_riders.add(ri)
            used_heads.add(hi)
    return observations


@dataclass
class Track:
    id: int
    box: tuple
    history: deque = field(default_factory=deque)
    missed: int = 0
    emitted: bool = False
    status: str = "unknown"
    ratio: float = 0.0
    confidence: float = 0.0
    head_box: tuple | None = None
    verification_confidence: float | None = None
    decision_source: str = "model"
    dark_ratio: float | None = None


class EvidenceTracker:
    def __init__(self, window=12, min_evidence=5, violation_ratio=.75, max_missed=15):
        if not (1 <= min_evidence <= window and .5 < violation_ratio <= 1 and max_missed >= 0):
            raise ValueError("Invalid evidence parameters")
        self.window, self.min_evidence = window, min_evidence
        self.threshold, self.max_missed = violation_ratio, max_missed
        self.tracks, self.next_id = {}, 1

    def update(self, observations):
        candidates = []
        for tid, track in self.tracks.items():
            for oi, obs in enumerate(observations):
                a, b = track.box, obs.box
                ax, ay = center(a)
                bx, by = center(b)
                distance = hypot(ax - bx, ay - by) / max(1, hypot(a[2]-a[0], a[3]-a[1]))
                overlap = iou(a, b)
                if overlap >= .15 or distance <= .3:
                    candidates.append((overlap - .25 * distance, tid, oi))
        matched_tracks, matched_obs, assignment = set(), set(), {}
        for _, tid, oi in sorted(candidates, reverse=True):
            if tid not in matched_tracks and oi not in matched_obs:
                matched_tracks.add(tid)
                matched_obs.add(oi)
                assignment[oi] = self.tracks[tid]
        for tid, track in list(self.tracks.items()):
            if tid not in matched_tracks:
                track.missed += 1
                track.history.append(("unknown", 0))
                track.status = "unknown"
                if track.missed > self.max_missed:
                    del self.tracks[tid]
        visible, events = [], []
        for oi, obs in enumerate(observations):
            track = assignment.get(oi)
            if track is None:
                track = Track(self.next_id, obs.box, deque(maxlen=self.window))
                self.tracks[track.id] = track
                self.next_id += 1
            track.box, track.missed = obs.box, 0
            track.head_box, track.confidence = obs.head_box, obs.confidence
            track.verification_confidence = obs.verification_confidence
            track.decision_source, track.dark_ratio = obs.decision_source, obs.dark_ratio
            track.history.append((obs.status, obs.confidence))
            known = [(s, c) for s, c in track.history if s != "unknown"]
            total = sum(c for _, c in known)
            track.ratio = sum(c for s, c in known if s == "no_helmet") / max(1e-9, total)
            track.status = "unknown"
            if obs.status != "unknown" and len(known) >= self.min_evidence:
                if obs.status == "no_helmet" and track.ratio >= self.threshold:
                    track.status = "no_helmet"
                    if not track.emitted:
                        events.append(track)
                        track.emitted = True
                elif obs.status == "helmet" and track.ratio <= 1 - self.threshold:
                    track.status = "helmet"
            visible.append(track)
        return visible, events
