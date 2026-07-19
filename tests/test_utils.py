from resumen2.utils import is_url, slugify, split_text


def test_slugify_normalizes_accents_and_symbols():
    assert slugify("El héroe: nivel DIOS!!") == "el-heroe-nivel-dios"


def test_url_detection_is_strict():
    assert is_url("https://example.com/video")
    assert not is_url("video.mp4")
    assert not is_url("example.com/video")


def test_split_text_keeps_everything_under_limit():
    text = "First sentence. " * 80
    chunks = split_text(text, 180)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 180 for chunk in chunks)
    assert " ".join(chunks).replace("  ", " ").strip() == text.strip()


def test_split_text_handles_a_single_long_token():
    chunks = split_text("x" * 450, 100)
    assert [len(chunk) for chunk in chunks] == [100, 100, 100, 100, 50]
