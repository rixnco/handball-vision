import pytest

from handball.timecode import parse_time_to_seconds, seconds_to_timecode


def test_parse_time_to_seconds() -> None:
    assert parse_time_to_seconds("90") == 90.0
    assert parse_time_to_seconds("01:30") == 90.0
    assert parse_time_to_seconds("00:01:30.5") == 90.5


def test_invalid_time() -> None:
    with pytest.raises(ValueError):
        parse_time_to_seconds("1:2:3:4")


def test_seconds_to_timecode_50_fps() -> None:
    assert seconds_to_timecode(90.5, 50.0) == "00:01:30:25"
