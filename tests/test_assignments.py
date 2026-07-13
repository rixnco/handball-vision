import pytest

from handball.assignments import TEAM_COLOR_CHOICES, build_team_assignments


def test_build_team_assignments_uses_explicit_team_name_and_color() -> None:
    assignments = build_team_assignments(
        team_1_name="PSG",
        team_1_color="red",
        team_1_side="zone_a",
        team_2_name="Nantes",
        team_2_color="Blue",
        team_2_side="zone_b",
    )

    assert assignments["zone_a"].team_name == "PSG"
    assert assignments["zone_a"].team_color == "RED"
    assert assignments["zone_a"].side_name == "zone_a"
    assert assignments["zone_b"].team_name == "Nantes"
    assert assignments["zone_b"].team_color == "BLUE"


def test_build_team_assignments_rejects_duplicate_sides() -> None:
    with pytest.raises(ValueError, match="different sides"):
        build_team_assignments(
            team_1_name="PSG",
            team_1_color="RED",
            team_1_side="zone_a",
            team_2_name="Nantes",
            team_2_color="BLUE",
            team_2_side="zone_a",
        )


def test_build_team_assignments_accepts_added_colors() -> None:
    assignments = build_team_assignments(
        team_1_name="PSG",
        team_1_color="GREEN",
        team_1_side="zone_a",
        team_2_name="Nantes",
        team_2_color="YELLOW",
        team_2_side="zone_b",
    )

    assert assignments["zone_a"].team_color == "GREEN"
    assert assignments["zone_b"].team_color == "YELLOW"


def test_build_team_assignments_rejects_unsupported_color() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        build_team_assignments(
            team_1_name="PSG",
            team_1_color="ORANGE",
            team_1_side="zone_a",
            team_2_name="Nantes",
            team_2_color="BLUE",
            team_2_side="zone_b",
        )


def test_team_color_choices_are_explicit() -> None:
    assert TEAM_COLOR_CHOICES == ("RED", "BLUE", "GREEN", "YELLOW")
