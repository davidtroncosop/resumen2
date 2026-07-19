import argparse

import pytest

from resumen2.cli import _percent_box


def test_percent_box_parses_subject_crop():
    assert _percent_box("45,0,100,100") == (45, 0, 100, 100)


def test_percent_box_rejects_tiny_or_malformed_crop():
    with pytest.raises(argparse.ArgumentTypeError):
        _percent_box("50,50,51,52")
    with pytest.raises(argparse.ArgumentTypeError):
        _percent_box("left,top,right,bottom")
