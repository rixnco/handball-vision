from pathlib import Path

from handball.change_detector import ChangeEvent, EventKind
from handball.export_csv import export_davinci_edl


def make_event(
    *, team_name: str, kind: EventKind, timestamp: float, frame_index: int
) -> ChangeEvent:
    return ChangeEvent(
        team_name=team_name,
        track_id=17,
        kind=kind,
        timestamp=timestamp,
        frame_index=frame_index,
        from_zone="waiting" if kind == "entry" else "crossing",
        to_zone="crossing" if kind == "entry" else "waiting",
        ground_source="ankles",
        ground_confidence=0.8,
    )


def test_export_edl_uses_resolve_color_names_for_red_and_blue(tmp_path: Path) -> None:
    events = [
        make_event(team_name="ACAD", kind="entry", timestamp=2.0, frame_index=100),
        make_event(team_name="Saleve", kind="exit", timestamp=4.0, frame_index=200),
    ]
    edl_path = tmp_path / "markers.edl"

    export_davinci_edl(
        events=events,
        path=edl_path,
        fps=50.0,
        pre_roll=0.0,
        colors={
            "ACAD": "RED",
            "Saleve": "BLUE",
        },
        title="Test markers",
    )

    content = edl_path.read_text(encoding="utf-8")

    assert "|C:ResolveColorRed" in content
    assert "|C:ResolveColorBlue" in content
