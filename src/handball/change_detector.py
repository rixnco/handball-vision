from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ObservedZone = Literal["waiting", "crossing"] | None
EventKind = Literal["entry", "exit"]


@dataclass(frozen=True, slots=True)
class ChangeEvent:
    team_name: str
    track_id: int
    kind: EventKind
    timestamp: float
    frame_index: int
    from_zone: str
    to_zone: str
    ground_source: str
    ground_confidence: float


@dataclass(slots=True)
class TrackTransitionState:
    confirmed_zone: ObservedZone = None
    confirmed_at: float | None = None
    candidate_zone: ObservedZone = None
    candidate_frames: int = 0
    last_seen_at: float = float("-inf")
    last_event_at: float = float("-inf")


@dataclass(slots=True)
class TransitionDetector:
    confirm_frames: int = 5
    transition_timeout: float = 4.0
    track_cooldown: float = 2.0
    stale_track_seconds: float = 10.0
    _states: dict[tuple[str, int], TrackTransitionState] = field(default_factory=dict)

    def update(
        self,
        *,
        team_name: str,
        track_id: int,
        observed_zone: ObservedZone,
        timestamp: float,
        frame_index: int,
        ground_source: str,
        ground_confidence: float,
    ) -> ChangeEvent | None:
        key = (team_name, track_id)
        state = self._states.setdefault(key, TrackTransitionState())
        state.last_seen_at = timestamp

        if observed_zone is None:
            state.candidate_zone = None
            state.candidate_frames = 0
            return None

        if observed_zone == state.confirmed_zone:
            state.candidate_zone = None
            state.candidate_frames = 0
            return None

        if observed_zone == state.candidate_zone:
            state.candidate_frames += 1
        else:
            state.candidate_zone = observed_zone
            state.candidate_frames = 1

        if state.candidate_frames < self.confirm_frames:
            return None

        previous_zone = state.confirmed_zone
        previous_time = state.confirmed_at
        state.confirmed_zone = observed_zone
        state.confirmed_at = timestamp
        state.candidate_zone = None
        state.candidate_frames = 0

        if previous_zone is None or previous_time is None:
            return None
        if timestamp - previous_time > self.transition_timeout:
            return None
        if timestamp - state.last_event_at < self.track_cooldown:
            return None

        if previous_zone == "waiting" and observed_zone == "crossing":
            kind: EventKind = "entry"
        elif previous_zone == "crossing" and observed_zone == "waiting":
            kind = "exit"
        else:
            return None

        state.last_event_at = timestamp
        return ChangeEvent(
            team_name=team_name,
            track_id=track_id,
            kind=kind,
            timestamp=timestamp,
            frame_index=frame_index,
            from_zone=previous_zone,
            to_zone=observed_zone,
            ground_source=ground_source,
            ground_confidence=ground_confidence,
        )

    def confirmed_zone(self, team_name: str, track_id: int) -> ObservedZone:
        state = self._states.get((team_name, track_id))
        return state.confirmed_zone if state is not None else None

    def candidate_progress(self, team_name: str, track_id: int) -> tuple[ObservedZone, int]:
        state = self._states.get((team_name, track_id))
        if state is None:
            return None, 0
        return state.candidate_zone, state.candidate_frames

    def prune(self, timestamp: float) -> None:
        expired = [
            key
            for key, state in self._states.items()
            if timestamp - state.last_seen_at > self.stale_track_seconds
        ]
        for key in expired:
            del self._states[key]
