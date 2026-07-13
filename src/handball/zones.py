from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

Point = tuple[int, int]
ZoneKind = Literal["waiting", "crossing"]
CANONICAL_ZONE_NAMES = ("zone_a", "zone_b")


@dataclass(frozen=True, slots=True)
class PolygonZone:
    kind: ZoneKind
    polygon: np.ndarray

    def __post_init__(self) -> None:
        polygon = np.asarray(self.polygon, dtype=np.int32)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            raise ValueError(f"Zone {self.kind!r} must contain at least three [x, y] points.")
        object.__setattr__(self, "polygon", polygon)

    def contains(self, point: Point) -> bool:
        return cv2.pointPolygonTest(self.polygon, point, False) >= 0


@dataclass(frozen=True, slots=True)
class ZoneSide:
    name: str
    color: str
    waiting: PolygonZone
    crossing: PolygonZone
    crop_padding: int = 120

    def classify(self, point: Point) -> ZoneKind | None:
        """Retourne la sous-zone contenant le point.

        La zone de crossing est prioritaire si les polygones se chevauchent.
        Il vaut toutefois mieux dessiner des zones non chevauchantes.
        """
        if self.crossing.contains(point):
            return "crossing"
        if self.waiting.contains(point):
            return "waiting"
        return None

    def crop_bounds(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        all_points = np.vstack((self.waiting.polygon, self.crossing.polygon))
        x, y, width, height = cv2.boundingRect(all_points)
        padding = max(0, self.crop_padding)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame_width, x + width + padding)
        y2 = min(frame_height, y + height + padding)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Empty crop for side {self.name!r}.")
        return x1, y1, x2, y2


@dataclass(frozen=True, slots=True)
class ZoneSet:
    sides: tuple[ZoneSide, ...]

    @classmethod
    def load(cls, path: str | Path) -> ZoneSet:
        config_path = Path(path)
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Zone configuration file not found: {config_path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc

        raw_sides = data.get("sides")
        if not isinstance(raw_sides, list):
            raise ValueError("The JSON document must contain a 'sides' list.")

        if len(raw_sides) != 2:
            raise ValueError("The JSON document must contain exactly two items in 'sides'.")

        sides: list[ZoneSide] = []
        seen_names: set[str] = set()
        for raw in raw_sides:
            if not isinstance(raw, dict):
                raise ValueError("Each zone side must be a JSON object.")

            raw_name = str(raw.get("name", "")).strip()
            name = raw_name if raw_name in CANONICAL_ZONE_NAMES else None
            if name is None or name in seen_names:
                expected = ", ".join(sorted(CANONICAL_ZONE_NAMES))
                raise ValueError(f"Zone side names must be unique and one of: {expected}.")
            seen_names.add(name)

            raw_zones = raw.get("zones")
            if not isinstance(raw_zones, dict):
                raise ValueError(f"Zone side {name!r} must contain a 'zones' object.")

            waiting = raw_zones.get("waiting")
            crossing = raw_zones.get("crossing")
            if waiting is None or crossing is None:
                raise ValueError(
                    f"Zone side {name!r} must define the 'waiting' and 'crossing' zones."
                )

            sides.append(
                ZoneSide(
                    name=name,
                    color=str(raw.get("color", "GREEN")),
                    crop_padding=int(raw.get("crop_padding", 120)),
                    waiting=PolygonZone("waiting", np.asarray(waiting, dtype=np.int32)),
                    crossing=PolygonZone("crossing", np.asarray(crossing, dtype=np.int32)),
                )
            )

        sides.sort(key=lambda side: side.name)
        return cls(tuple(sides))

    def by_name(self, name: str) -> ZoneSide:
        for side in self.sides:
            if side.name == name:
                return side
        raise KeyError(name)
