from __future__ import annotations

from dataclasses import dataclass

TEAM_COLOR_CHOICES = ("RED", "BLUE", "GREEN", "YELLOW")


@dataclass(frozen=True, slots=True)
class TeamAssignment:
    team_name: str
    team_color: str
    side_name: str


def build_team_assignments(
    *,
    team_1_name: str,
    team_1_color: str,
    team_1_side: str,
    team_2_name: str,
    team_2_color: str,
    team_2_side: str,
) -> dict[str, TeamAssignment]:
    if team_1_side == team_2_side:
        raise ValueError("The two teams must be assigned to different sides.")

    normalized = {
        "team_1_name": team_1_name.strip(),
        "team_2_name": team_2_name.strip(),
        "team_1_color": team_1_color.strip().upper(),
        "team_2_color": team_2_color.strip().upper(),
    }
    for field_name, value in normalized.items():
        if not value:
            raise ValueError(f"{field_name} must not be empty.")

    for field_name in ("team_1_color", "team_2_color"):
        color = normalized[field_name]
        if color not in TEAM_COLOR_CHOICES:
            allowed = ", ".join(TEAM_COLOR_CHOICES)
            raise ValueError(f"{field_name} must be one of: {allowed}.")

    return {
        team_1_side: TeamAssignment(
            team_name=normalized["team_1_name"],
            team_color=normalized["team_1_color"],
            side_name=team_1_side,
        ),
        team_2_side: TeamAssignment(
            team_name=normalized["team_2_name"],
            team_color=normalized["team_2_color"],
            side_name=team_2_side,
        ),
    }
