# vehicle_detection/detector.py
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    conf: float
    cls_name: str
    lane_idx: int

class VehicleDetector:
    def __init__(
        self,
        yolo_model_path: str = "yolov8n.pt",
        lane_polygons: Optional[List[np.ndarray]] = None,
        device: str = "cpu",
        classes: Optional[List[str]] = None,
        single_lane_mode: bool = False   # ✅ added flag
    ):
        from ultralytics import YOLO
        self.model = YOLO(yolo_model_path)
        self.device = device
        self.classes = classes or [
            "car","bus","truck","motorbike","bicycle",
            "ambulance","fire truck","police car"
        ]
        self.lane_polygons = lane_polygons
        self.frame_shape = None
        self.single_lane_mode = single_lane_mode   # ✅ store the flag

    def _ensure_lanes(self, frame: np.ndarray, num_lanes: int = 4, orientation: str = "vertical"):
        if self.lane_polygons is not None:
            return

        h, w = frame.shape[:2]

        # ✅ If single-lane mode is enabled → treat whole frame as one lane
        if self.single_lane_mode:
            self.lane_polygons = [np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.int32)]
            return

        # Otherwise auto-split into multiple lanes
        polys = []
        if orientation == "vertical":
            step = w // num_lanes
            for i in range(num_lanes):
                x0, x1 = i * step, w if i == num_lanes - 1 else (i + 1) * step
                polys.append(np.array([[x0, 0], [x1, 0], [x1, h], [x0, h]], dtype=np.int32))
        else:
            step = h // num_lanes
            for i in range(num_lanes):
                y0, y1 = i * step, h if i == num_lanes - 1 else (i + 1) * step
                polys.append(np.array([[0, y0], [w, y0], [w, y1], [0, y1]], dtype=np.int32))
        self.lane_polygons = polys

    def _assign_lane(self, point: Tuple[int, int]) -> int:
        px, py = point
        for idx, poly in enumerate(self.lane_polygons):
            if cv2.pointPolygonTest(poly, (float(px), float(py)), False) >= 0:
                return idx
        return -1

    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], Dict[int, int]]:
        if self.frame_shape is None:
            self.frame_shape = frame.shape
            self._ensure_lanes(frame)

        results = self.model.predict(source=frame, device=self.device, verbose=False)[0]
        dets: List[Detection] = []
        counts: Dict[int, int] = {}

        for b in results.boxes:
            cls_id = int(b.cls.item())
            cls_name = results.names.get(cls_id, str(cls_id))
            if cls_name not in self.classes:
                continue
            conf = float(b.conf.item())
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w // 2, y1 + h // 2
            lane = self._assign_lane((cx, cy))
            if lane >= 0:
                dets.append(Detection((x1, y1, w, h), conf, cls_name, lane))
                counts[lane] = counts.get(lane, 0) + 1

        for i in range(len(self.lane_polygons)):
            counts.setdefault(i, 0)

        return dets, counts

    def draw_overlay(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        counts: Dict[int, int],
        active_lane: Optional[int] = None
    ) -> np.ndarray:
        vis = frame.copy()

        # ✅ Only draw lane polygons if not in single-lane mode
        if not self.single_lane_mode:
            for idx, poly in enumerate(self.lane_polygons):
                color = (0, 200, 0) if active_lane == idx else (80, 80, 80)
                cv2.polylines(vis, [poly], True, color, 2)

                M = cv2.moments(poly)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx, cy = poly[:, 0].mean().astype(int), poly[:, 1].mean().astype(int)
                cv2.putText(vis, f"Lane {idx}: {counts.get(idx,0)}",
                            (cx - 60, cy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255,255,255), 2)
        else:
            # In single-lane mode just show total count
            cv2.putText(vis, f"Vehicles: {sum(counts.values())}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255,255,255), 2)

        # Draw detections
        for d in detections:
            x, y, w, h = d.bbox
            color = (0, 255, 255) if d.cls_name in ["ambulance","fire truck","police car"] else (255, 128, 0)
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
            cv2.putText(vis, f"{d.cls_name} {d.conf:.2f}",
                        (x, max(15, y-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return vis
