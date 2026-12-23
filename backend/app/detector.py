"""YOLOv8 obstacle detector wrapper."""

import time

import numpy as np
from ultralytics import YOLO

from .config import CONF, FOCAL_PX, MODEL_PATH
from .distance import direction, estimate_distance
from .risk import advise, build_message, level, score_obstacle


class Detector:
    """Runs YOLOv8 inference on one frame and returns ranked obstacle alerts."""

    def __init__(self):
        self.model = YOLO(MODEL_PATH)

    def run(self, frame: np.ndarray) -> dict:
        start = time.perf_counter()
        h, w = frame.shape[:2]
        result = self.model(frame, conf=CONF, imgsz=640, verbose=False)[0]
        obstacles = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            name = self.model.names[int(box.cls[0])]
            dist = estimate_distance(name, y2 - y1, FOCAL_PX)
            side = direction(x1, x2, w)
            score = score_obstacle(name, dist, side)
            obstacles.append({
                'object': name,
                'confidence': round(float(box.conf[0]), 2),
                'distance_m': None if dist is None else round(dist, 1),
                'direction': side,
                'risk_score': score,
                'risk_level': level(score),
                'bbox': [round(v) for v in (x1, y1, x2, y2)],
            })
        # Highest-risk obstacle drives overall risk and spoken guidance.
        obstacles.sort(key=lambda o: o['risk_score'], reverse=True)
        top = obstacles[0] if obstacles else None
        advice = advise(obstacles)
        return {
            'overall_risk': top['risk_level'] if top else 'Low',
            'advice': advice,
            'message': build_message(top, advice),
            'obstacles': obstacles[:5],
            'inference_ms': round((time.perf_counter() - start) * 1000, 1),
        }
