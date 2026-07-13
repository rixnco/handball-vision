from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TrackObservation:
    frame_index: int
    timestamp: float
    team_name: str
    track_id: int
    observed_zone: str | None
    ground_source: str
    ground_confidence: float


@dataclass(slots=True)
class TrackHistory:
    max_observations: int = 200
    _tracks: dict[tuple[str, int], deque[TrackObservation]] = field(default_factory=dict)

    def add(self, observation: TrackObservation) -> None:
        key = observation.team_name, observation.track_id
        history = self._tracks.setdefault(key, deque(maxlen=self.max_observations))
        history.append(observation)

    def observations(self, team_name: str, track_id: int) -> tuple[TrackObservation, ...]:
        return tuple(self._tracks.get((team_name, track_id), ()))

    def prune_before(self, timestamp: float) -> None:
        empty: list[tuple[str, int]] = []
        for key, observations in self._tracks.items():
            while observations and observations[0].timestamp < timestamp:
                observations.popleft()
            if not observations:
                empty.append(key)
        for key in empty:
            del self._tracks[key]
