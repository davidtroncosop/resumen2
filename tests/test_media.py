import pytest

from resumen2.media import keep_intervals


def test_keep_intervals_removes_silences_but_preserves_padding():
    keeps, removed = keep_intervals(
        100.0,
        [(10.0, 20.0), (50.0, 55.0)],
        padding=1.0,
        max_removal_percent=50.0,
    )
    assert keeps == [(0.0, 11.0), (19.0, 51.0), (54.0, 100.0)]
    assert removed == pytest.approx(11.0)


def test_keep_intervals_rejects_an_unsafe_amount_of_cutting():
    keeps, removed = keep_intervals(
        100.0,
        [(5.0, 90.0)],
        padding=0.0,
        max_removal_percent=35.0,
    )
    assert keeps == [(0.0, 100.0)]
    assert removed == 0.0


def test_keep_intervals_merges_overlaps():
    keeps, removed = keep_intervals(
        30.0,
        [(5.0, 10.0), (9.0, 15.0)],
        padding=0.0,
        max_removal_percent=90.0,
    )
    assert keeps == [(0.0, 5.0), (15.0, 30.0)]
    assert removed == pytest.approx(10.0 / 30.0 * 100)
