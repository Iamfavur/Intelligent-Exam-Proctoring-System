import time
from typing import Dict, Any
import numpy as np
import cv2
import torch
from facenet_pytorch import MTCNN
from ultralytics import YOLO
from .utils import RollingFlag, put_label, draw_box, preprocess_bgr_to_rgb, to_bgr, compute_head_pose_flags

COCO_PHONE_NAME = "cell phone"
COCO_BOOK_NAME = "book"


class ProctorMonitor:
    """Per-frame monitoring: head pose (away), multi-face, and YOLO objects (phone/book)."""

    def __init__(self, device: str | None = None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.mtcnn = MTCNN(keep_all=True, device=self.device)
        self.yolo = YOLO("yolov8n.pt")  # auto-download
        self.yolo.to(self.device)
        # event timers (seconds)
        self.away_flag = RollingFlag(hold_seconds=2.5)
        self.multi_flag = RollingFlag(hold_seconds=1.0)
        self.phone_flag = RollingFlag(hold_seconds=1.0)
        self.book_flag = RollingFlag(hold_seconds=1.0)
        # counters
        self.counters = {"away_events": 0, "multi_face_events": 0,
                         "phone_events": 0, "book_events": 0}
        # NEW: cumulative durations in seconds
        self.durations = {"away_seconds": 0.0, "multi_face_seconds": 0.0,
                          "phone_seconds": 0.0, "book_seconds": 0.0}
        self.last_update_time = None
        self.last_yolo_time = 0.0
        self.yolo_interval = 0.6  # seconds
        self.last_objects = []

    def process_frame(self, frame_bgr) -> tuple[np.ndarray, Dict[str, Any]]:
        """Return annotated frame and info dict with current state and cumulative counters."""
        h, w = frame_bgr.shape[:2]
        rgb = preprocess_bgr_to_rgb(frame_bgr)
        # compute delta time since last frame
        now = time.time()
        dt = 0.0 if self.last_update_time is None else (
            now - self.last_update_time)
        self.last_update_time = now
        # faces + keypoints
        boxes, probs, landmarks = self.mtcnn.detect(rgb, landmarks=True)
        face_count = 0 if boxes is None else len(boxes)
        annotated = frame_bgr.copy()

        # Multi-face detection
        multi_trigger = self.multi_flag.update(face_count and face_count > 1)
        if multi_trigger:
            self.counters["multi_face_events"] += 1

        # Away detection via head pose heuristics
        away_now = True  # default if no face
        if boxes is not None and landmarks is not None and face_count > 0:
            # pick primary (largest) face
            areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes]
            idx = int(np.argmax(areas))
            box = boxes[idx]
            kps = landmarks[idx]  # (5,2)
            away_now = compute_head_pose_flags(kps, box)
            # draw primary
            draw_box(annotated, box, color=(0, 255, 0), label="Primary")
            for (x, y) in kps:
                cv2.circle(annotated, (int(x), int(y)), 2, (0, 255, 255), -1)
        away_trigger = self.away_flag.update(away_now)
        if away_trigger:
            self.counters["away_events"] += 1

        # YOLO objects (sampled)
        now = time.time()
        detect_now = (now - self.last_yolo_time) >= self.yolo_interval
        phone_present = False
        book_present = False
        if detect_now:
            self.last_yolo_time = now
            # run on resized for speed
            short = 640
            scale = short / max(h, w)
            resized = cv2.resize(rgb, (int(w*scale), int(h*scale)))
            results = self.yolo.predict(
                resized,
                imgsz=640,  # ensure stride-multiple to silence warnings
                conf=0.4,
                verbose=False,
                device=self.device
            )
            found = []
            for r in results:
                names = r.names
                for b in r.boxes:
                    cls_id = int(b.cls.item())
                    name = names.get(cls_id, str(cls_id))
                    conf = float(b.conf.item())
                    if name in (COCO_PHONE_NAME, COCO_BOOK_NAME):
                        # scale bbox back to original frame
                        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                        x1, y1, x2, y2 = [v/scale for v in (x1, y1, x2, y2)]
                        found.append((name, conf, (x1, y1, x2, y2)))
            self.last_objects = found
        # draw last objects
        for name, conf, box in self.last_objects:
            color = (0, 0, 255) if name == COCO_PHONE_NAME else (255, 0, 0)
            draw_box(annotated, box, color=color, label=f"{name} {conf:.2f}")
            if name == COCO_PHONE_NAME:
                phone_present = True
            if name == COCO_BOOK_NAME:
                book_present = True

        # Rolling triggers accumulate event counters
        phone_trigger = self.phone_flag.update(phone_present)
        book_trigger = self.book_flag.update(book_present)
        if phone_trigger:
            self.counters["phone_events"] += 1
        if book_trigger:
            self.counters["book_events"] += 1

        # NEW: accumulate durations (seconds) for current states
        multi_active = face_count > 1
        if away_now:
            self.durations["away_seconds"] += dt
        if multi_active:
            self.durations["multi_face_seconds"] += dt
        if phone_present:
            self.durations["phone_seconds"] += dt
        if book_present:
            self.durations["book_seconds"] += dt

        # HUD
        put_label(annotated, f"Faces: {face_count}", (10, 28))
        put_label(
            annotated,
            f"Looking away: {'YES' if away_now else 'NO'}",
            (10, 56),
            color=(0, 0, 255) if away_now else (0, 255, 0),
        )
        put_label(
            annotated,
            f"Phone detected: {'YES' if phone_present else 'NO'}",
            (10, 84),
            color=(0, 0, 255) if phone_present else (0, 255, 0),
        )
        put_label(
            annotated,
            f"Book detected: {'YES' if book_present else 'NO'}",
            (10, 112),
            color=(0, 0, 255) if book_present else (0, 255, 0),
        )
        put_label(
            annotated,
            f"Totals - Looking away/Multiple faces/Phone/Book: "
            f"{self.counters['away_events']}/{self.counters['multi_face_events']}/"
            f"{self.counters['phone_events']}/{self.counters['book_events']}",
            (10, 140),
        )

        info = {
            "face_count": face_count,
            "away_now": away_now,
            "phone_present": phone_present,
            "book_present": book_present,
            "counters": dict(self.counters),
            "durations": dict(self.durations),  # NEW: expose durations
        }
        return annotated, info
