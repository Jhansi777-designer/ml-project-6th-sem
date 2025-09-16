# vehicle_detection/emergency_detector.py
from typing import Dict, List, Tuple
import numpy as np
import cv2
from .detector import Detection

class EmergencyDetector:
    def __init__(self, history: int = 20, flash_delta: float = 25.0, corr_threshold: float = -0.3):
        self.history = history
        self.flash_delta = flash_delta
        self.corr_threshold = corr_threshold
        self.buffers = {}
        self.emergency_labels = {"ambulance", "fire truck", "firetruck", "police car", "police", "rescue"}

    def _update_buffers(self, lane_idx: int, roi: np.ndarray):
        if lane_idx not in self.buffers:
            self.buffers[lane_idx] = {"r": [], "b": []}
        if roi.size == 0:
            r_mean = b_mean = 0.0
        else:
            b_mean = float(np.mean(roi[:, :, 0]))
            r_mean = float(np.mean(roi[:, :, 2]))
        self.buffers[lane_idx]["r"].append(r_mean)
        self.buffers[lane_idx]["b"].append(b_mean)
        for k in ["r", "b"]:
            if len(self.buffers[lane_idx][k]) > self.history:
                self.buffers[lane_idx][k] = self.buffers[lane_idx][k][-self.history:]

    def _is_flashing(self, lane_idx: int) -> bool:
        rb = self.buffers.get(lane_idx)
        if not rb or len(rb["r"]) < max(6, self.history // 2):
            return False
        r = np.array(rb["r"], dtype=np.float32)
        b = np.array(rb["b"], dtype=np.float32)
        if (r.max() - r.min() < self.flash_delta) or (b.max() - b.min() < self.flash_delta):
            return False
        r0 = r - r.mean()
        b0 = b - b.mean()
        denom = (np.linalg.norm(r0) * np.linalg.norm(b0)) + 1e-6
        corr = float(np.dot(r0, b0) / denom)
        return corr <= self.corr_threshold

    def detect_emergencies(self, frame: np.ndarray, detections: List[Detection]) -> Dict[int, bool]:
        lane_flags = {}
        for d in detections:
            lbl = d.cls_name.lower()
            if any(lbl == e or e in lbl for e in self.emergency_labels):
                lane_flags[d.lane_idx] = True

        per_lane_boxes = {}
        for d in detections:
            if d.lane_idx not in per_lane_boxes:
                per_lane_boxes[d.lane_idx] = d
            else:
                if d.bbox[2] * d.bbox[3] > per_lane_boxes[d.lane_idx].bbox[2] * per_lane_boxes[d.lane_idx].bbox[3]:
                    per_lane_boxes[d.lane_idx] = d

        for lane_idx, d in per_lane_boxes.items():
            if lane_flags.get(lane_idx):
                continue
            x, y, w, h = d.bbox
            roi = frame[max(0, y): y + h, max(0, x): x + w]
            self._update_buffers(lane_idx, roi)
            if self._is_flashing(lane_idx):
                lane_flags[lane_idx] = True

        all_lanes = {d.lane_idx for d in detections}
        for li in all_lanes:
            lane_flags.setdefault(li, False)
        return lane_flags
