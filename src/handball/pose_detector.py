from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@dataclass(frozen=True, slots=True)
class GroundPoint:
    x: int
    y: int
    source: str
    confidence: float

    @property
    def point(self) -> tuple[int, int]:
        return self.x, self.y


@dataclass(frozen=True, slots=True)
class PersonPose:
    track_id: int | None
    box: tuple[int, int, int, int]
    confidence: float
    ground: GroundPoint | None
    zone_name: str


class PoseTracker:
    """YOLO Pose + tracker Ultralytics, avec un tracker persistant par zone."""

    def __init__(
        self,
        model: str | Path = "yolo11m-pose.pt",
        tracker: str = "bytetrack.yaml",
        device: str = "0",
        imgsz: int = 1280,
        confidence: float = 0.30,
        iou: float = 0.60,
        keypoint_confidence: float = 0.35,
        quantize: bool = False,
    ) -> None:
        self.model_path = str(model)
        self.tracker = tracker
        self.device = device
        self.imgsz = imgsz
        self.confidence = confidence
        self.iou = iou
        self.keypoint_confidence = keypoint_confidence
        self.quantize = quantize
        self._models: dict[str, YOLO] = {}

    def _model_for_zone(self, zone_name: str) -> YOLO:
        model = self._models.get(zone_name)
        if model is None:
            model = YOLO(self.model_path)
            self._models[zone_name] = model
        return model

    def track_crop(
        self,
        crop: np.ndarray,
        zone_name: str,
        origin: tuple[int, int],
    ) -> list[PersonPose]:
        model = self._model_for_zone(zone_name)
        results = model.track(
            crop,
            persist=True,
            tracker=self.tracker,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.confidence,
            iou=self.iou,
            classes=[0],
            quantize=self.quantize,
            verbose=False,
        )
        if not results:
            return []
        return self._extract(results[0], zone_name=zone_name, origin=origin)

    def _extract(self, result: Any, zone_name: str, origin: tuple[int, int]) -> list[PersonPose]:
        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        ids = (
            [int(value) for value in result.boxes.id.int().cpu().tolist()]
            if result.boxes.id is not None
            else [None] * len(boxes)
        )

        keypoints_xy = None
        keypoints_conf = None
        if result.keypoints is not None:
            keypoints_xy = result.keypoints.xy.cpu().numpy()
            if result.keypoints.conf is not None:
                keypoints_conf = result.keypoints.conf.cpu().numpy()

        ox, oy = origin
        people: list[PersonPose] = []
        for index, raw_box in enumerate(boxes):
            local_xy = keypoints_xy[index] if keypoints_xy is not None else None
            local_conf = keypoints_conf[index] if keypoints_conf is not None else None
            ground = self._estimate_ground(local_xy, local_conf)

            x1, y1, x2, y2 = (int(round(value)) for value in raw_box)
            global_box = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
            global_ground = None
            if ground is not None:
                global_ground = GroundPoint(
                    x=ground.x + ox,
                    y=ground.y + oy,
                    source=ground.source,
                    confidence=ground.confidence,
                )

            people.append(
                PersonPose(
                    track_id=ids[index],
                    box=global_box,
                    confidence=float(confidences[index]),
                    ground=global_ground,
                    zone_name=zone_name,
                )
            )
        return people

    def _estimate_ground(
        self,
        xy: np.ndarray | None,
        conf: np.ndarray | None,
    ) -> GroundPoint | None:
        """Chevilles d'abord, genoux ensuite. Aucun repli sur la bounding box."""
        if xy is None:
            return None

        ankles = self._valid_keypoints(xy, conf, (LEFT_ANKLE, RIGHT_ANKLE))
        if len(ankles) == 2:
            x = round((ankles[0][0] + ankles[1][0]) / 2)
            y = round(max(ankles[0][1], ankles[1][1]))
            return GroundPoint(x, y, "ankles", min(ankles[0][2], ankles[1][2]))
        if len(ankles) == 1:
            x, y, confidence = ankles[0]
            return GroundPoint(round(x), round(y), "ankle", confidence)

        knees = self._valid_keypoints(xy, conf, (LEFT_KNEE, RIGHT_KNEE))
        if len(knees) == 2:
            # Use the midpoint between the knees as a conservative spatial proxy.
            # On ne fabrique volontairement pas un pied au bas de la bounding box.
            x = round((knees[0][0] + knees[1][0]) / 2)
            y = round(max(knees[0][1], knees[1][1]))
            return GroundPoint(x, y, "knees", min(knees[0][2], knees[1][2]))
        if len(knees) == 1:
            x, y, confidence = knees[0]
            return GroundPoint(round(x), round(y), "knee", confidence)
        return None

    def _valid_keypoints(
        self,
        xy: np.ndarray,
        conf: np.ndarray | None,
        indices: tuple[int, ...],
    ) -> list[tuple[float, float, float]]:
        valid: list[tuple[float, float, float]] = []
        for index in indices:
            if index >= len(xy):
                continue
            x, y = float(xy[index][0]), float(xy[index][1])
            confidence = float(conf[index]) if conf is not None and index < len(conf) else 1.0
            if x > 0 and y > 0 and confidence >= self.keypoint_confidence:
                valid.append((x, y, confidence))
        return valid
