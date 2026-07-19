from resumen2.metadata import _clean_title, _hook


def test_title_is_clean_and_limited():
    assert _clean_title('  "A   Great Title"  ', "fallback") == "A Great Title"
    assert len(_clean_title("x" * 150, "fallback")) == 100


def test_hook_configuration_wins():
    assert _hook("HOW DID HE SURVIVE?", "auto") == "HOW DID HE SURVIVE?"
    assert _hook("GOD LEVEL", "auto") == "NO ONE SAW IT COMING"
    assert _hook("unexpected", "auto") == "NO ONE SAW IT COMING"
    assert _hook("GOD LEVEL", "none") == ""
    assert _hook("GOD LEVEL", "Custom hook") == "Custom hook"
