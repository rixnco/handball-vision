import json

import numpy as np
import pytest

from handball.zones import PolygonZone, ZoneSet, ZoneSide


def make_side() -> ZoneSide:
    return ZoneSide(
        name="zone_a",
        color="RED",
        crop_padding=10,
        waiting=PolygonZone(
            "waiting",
            np.asarray([[10, 10], [40, 10], [40, 40], [10, 40]]),
        ),
        crossing=PolygonZone(
            "crossing",
            np.asarray([[50, 10], [80, 10], [80, 40], [50, 40]]),
        ),
    )


def test_classify_waiting_and_crossing() -> None:
    side = make_side()
    assert side.classify((20, 20)) == "waiting"
    assert side.classify((60, 20)) == "crossing"
    assert side.classify((45, 20)) is None


def test_crop_covers_both_zones_with_padding() -> None:
    side = make_side()
    assert side.crop_bounds(100, 100) == (0, 0, 91, 51)


def test_load_zone_set_from_neutral_sides_config(tmp_path) -> None:
    config_path = tmp_path / "zones.json"
    config_path.write_text(
        json.dumps(
            {
                "image": {"width": 100, "height": 100},
                "sides": [
                    {
                        "name": "zone_b",
                        "crop_padding": 20,
                        "zones": {
                            "waiting": [[50, 10], [80, 10], [80, 40], [50, 40]],
                            "crossing": [[50, 50], [80, 50], [80, 80], [50, 80]],
                        },
                    },
                    {
                        "name": "zone_a",
                        "crop_padding": 10,
                        "zones": {
                            "waiting": [[10, 10], [40, 10], [40, 40], [10, 40]],
                            "crossing": [[10, 50], [40, 50], [40, 80], [10, 80]],
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    zone_set = ZoneSet.load(config_path)

    assert [side.name for side in zone_set.sides] == ["zone_a", "zone_b"]
    assert zone_set.by_name("zone_a").crop_padding == 10
    assert zone_set.by_name("zone_b").classify((60, 20)) == "waiting"


def test_load_zone_set_rejects_legacy_team_config(tmp_path) -> None:
    config_path = tmp_path / "zones.json"
    config_path.write_text(
        json.dumps(
            {
                "image": {"width": 100, "height": 100},
                "teams": [
                    {
                        "name": "team_a",
                        "color": "RED",
                        "crop_padding": 10,
                        "zones": {
                            "waiting": [[10, 10], [40, 10], [40, 40], [10, 40]],
                            "crossing": [[10, 50], [40, 50], [40, 80], [10, 80]],
                        },
                    },
                    {
                        "name": "team_b",
                        "color": "BLUE",
                        "crop_padding": 20,
                        "zones": {
                            "waiting": [[50, 10], [80, 10], [80, 40], [50, 40]],
                            "crossing": [[50, 50], [80, 50], [80, 80], [50, 80]],
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="'sides' list"):
        ZoneSet.load(config_path)
