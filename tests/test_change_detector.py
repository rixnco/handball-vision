from handball.change_detector import TransitionDetector


def feed(
    detector: TransitionDetector,
    zones: list[str | None],
    *,
    start: float = 0.0,
    step: float = 0.1,
):
    events = []
    for index, zone in enumerate(zones):
        event = detector.update(
            team_name="PSG",
            track_id=17,
            observed_zone=zone,
            timestamp=start + index * step,
            frame_index=index,
            ground_source="ankles",
            ground_confidence=0.8,
        )
        if event is not None:
            events.append(event)
    return events


def test_waiting_then_crossing_produces_entry() -> None:
    detector = TransitionDetector(
        confirm_frames=2,
        transition_timeout=2.0,
        track_cooldown=0.0,
    )
    events = feed(detector, ["waiting", "waiting", None, "crossing", "crossing"])
    assert len(events) == 1
    assert events[0].kind == "entry"
    assert events[0].from_zone == "waiting"
    assert events[0].to_zone == "crossing"


def test_crossing_then_waiting_produces_exit() -> None:
    detector = TransitionDetector(
        confirm_frames=2,
        transition_timeout=2.0,
        track_cooldown=0.0,
    )
    events = feed(detector, ["crossing", "crossing", "waiting", "waiting"])
    assert len(events) == 1
    assert events[0].kind == "exit"


def test_single_frame_does_not_confirm_zone() -> None:
    detector = TransitionDetector(confirm_frames=2)
    events = feed(detector, ["waiting", "crossing", "waiting", "crossing"])
    assert events == []


def test_transition_after_timeout_is_ignored() -> None:
    detector = TransitionDetector(
        confirm_frames=2,
        transition_timeout=0.5,
        track_cooldown=0.0,
    )
    feed(detector, ["waiting", "waiting"], start=0.0)
    events = feed(detector, ["crossing", "crossing"], start=2.0)
    assert events == []
