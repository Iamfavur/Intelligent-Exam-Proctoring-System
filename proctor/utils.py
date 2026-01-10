import os
import time
import math
import cv2
import numpy as np
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
MONITOR_LOG_PATH = os.path.join(
    DATA_DIR, "monitor_log.json")  # persistent offences log


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.flatten()
    b = b.flatten()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


class RollingFlag:
    def __init__(self, hold_seconds: float):
        self.hold = hold_seconds
        self.active_since = None

    def update(self, is_active: bool) -> bool:
        now = time.time()
        if is_active:
            if self.active_since is None:
                self.active_since = now
            return (now - self.active_since) >= self.hold
        else:
            self.active_since = None
            return False


def put_label(img, text, org=(10, 30), color=(0, 255, 0)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA)


def draw_box(img, box, color=(0, 255, 0), label=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.rectangle(img, (x1, y1 - 22), (x1 + 8*len(label), y1), color, -1)
        cv2.putText(img, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def compute_head_pose_flags(kps, box):
    """Return True if head pose suggests looking away based on simple yaw/pitch heuristics."""
    # kps: np.array shape (5,2) in order [left_eye, right_eye, nose, mouth_left, mouth_right]
    left_eye, right_eye, nose, mouth_l, mouth_r = kps
    eyes_center = (left_eye + right_eye) / 2.0
    mouth_center = (mouth_l + mouth_r) / 2.0
    eye_dist = np.linalg.norm(right_eye - left_eye) + 1e-6
    # Yaw: horizontal offset of nose from eyes midpoint normalized by eye distance
    yaw_ratio = (nose[0] - eyes_center[0]) / eye_dist
    # Pitch: relative vertical position of nose between eyes and mouth
    eyes_to_mouth = (mouth_center[1] - eyes_center[1]) + 1e-6
    pitch_pos = (nose[1] - eyes_center[1]) / \
        eyes_to_mouth  # ~0 near eyes, ~1 near mouth
    # Heuristics
    yaw_away = abs(yaw_ratio) > 0.45
    pitch_away = (pitch_pos < 0.15) or (pitch_pos > 0.85)
    # Face size relative to frame to detect too small (leaning away)
    w = abs(box[2] - box[0])
    h = abs(box[3] - box[1])
    face_area = w * h
    img_area = None
    return yaw_away or pitch_away


def preprocess_bgr_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# ---- Monitoring log helpers ----


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_monitor_log() -> dict:
    """Load monitor log JSON, returning a dict with shape {'users': {name: {...}}, 'updated_at': ...}."""
    if os.path.exists(MONITOR_LOG_PATH):
        try:
            import json
            with open(MONITOR_LOG_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"users": {}, "updated_at": _now_iso()}


def _save_monitor_log(log: dict) -> None:
    """Persist monitor log JSON to disk."""
    import json
    os.makedirs(os.path.dirname(MONITOR_LOG_PATH), exist_ok=True)
    log["updated_at"] = _now_iso()
    with open(MONITOR_LOG_PATH, "w") as f:
        json.dump(log, f, indent=2)


def record_offences(user_name: str, counters: dict) -> dict:
    """
    Aggregate and append a monitoring session to the offences log for a user.
    - Aggregates into users[name]['total'].
    - Appends session record with timestamp.
    Returns the updated log dict.
    """
    log = _load_monitor_log()
    users = log.setdefault("users", {})
    name = user_name.strip()
    if name not in users:
        users[name] = {"total": {k: 0 for k in counters.keys()},
                       "sessions": []}
    # aggregate totals
    for k, v in counters.items():
        users[name]["total"][k] = users[name]["total"].get(k, 0) + int(v)
    # append session entry
    users[name]["sessions"].append(
        {"ts": _now_iso(), "counts": {k: int(v) for k, v in counters.items()}})
    _save_monitor_log(log)
    return log
