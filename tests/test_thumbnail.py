import base64
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from resumen2.config import Settings
from resumen2.metadata import VideoMetadata
from resumen2.thumbnail import (
    CANVAS_SIZE,
    _bounded_box,
    _compact_label,
    _compose_magazine,
    _crop_percent,
    _cutout_is_usable,
    _expanded_subject_box,
    _focus_cutout_on_face,
    _frame_quality,
    _prepare_cutout,
    _request_integrated_base,
    _youtube_image,
    apply_contextual_thumbnail_overlay,
)


def _cutout(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((20, 10, size[0] - 20, size[1] // 2), fill=(*color, 255))
    draw.rounded_rectangle(
        (size[0] // 4, size[1] // 3, size[0] * 3 // 4, size[1]),
        radius=60,
        fill=(*color, 255),
    )
    return image


def test_magazine_composition_and_youtube_export(tmp_path: Path):
    background = Image.new("RGB", CANVAS_SIZE, (24, 55, 96))
    hero = _cutout((620, 720), (240, 178, 55))
    secondary = _cutout((430, 540), (72, 170, 235))

    outputs: list[bytes] = []
    for layout in (1, 2, 3):
        composed = _compose_magazine(
            background,
            hero,
            secondary,
            "HOW DID HE SURVIVE?",
            layout,
        )
        assert composed.size == CANVAS_SIZE
        raw = tmp_path / f"raw-{layout}.png"
        final = tmp_path / f"thumbnail-{layout}.jpg"
        composed.save(raw)
        _youtube_image(raw, final)
        assert final.is_file()
        assert final.stat().st_size < 2 * 1024 * 1024
        outputs.append(final.read_bytes())

    assert len(set(outputs)) == 3


def test_compact_label_replaces_long_questions_with_one_power_idea():
    assert _compact_label("He finally awakened the strongest system") == "AWAKENED"
    assert _compact_label("How can he survive?") == "SURVIVE?"
    assert _compact_label("Level F") == "LEVEL F"
    assert _compact_label("F Rank Hunter") == "F-RANK"
    assert _compact_label("weak") == "WEAK?"


def test_contextual_overlay_chooses_label_from_anime_metadata(tmp_path: Path):
    source = tmp_path / "integrated-base.png"
    Image.new("RGB", CANVAS_SIZE, (24, 55, 96)).save(source)
    metadata = VideoMetadata(
        title="He Was the Weakest Hunter Until His System Awakened",
        description="",
        tags=(),
        hook="CAN HE SURVIVE?",
    )
    raw = tmp_path / "thumbnail-raw.png"
    final = tmp_path / "thumbnail.jpg"

    result = apply_contextual_thumbnail_overlay(source, metadata, raw, final)

    assert result == final
    assert raw.is_file()
    assert final.is_file()
    assert final.stat().st_size < 2 * 1024 * 1024
    with Image.open(final) as image:
        assert image.size == CANVAS_SIZE
    assert final.read_bytes() != source.read_bytes()


def test_gpt_image_2_integration_uses_all_references_and_project_prompt(
    tmp_path: Path,
    monkeypatch,
):
    import openai

    first = tmp_path / "guide.png"
    second = tmp_path / "character.png"
    Image.new("RGB", (128, 72), (24, 55, 96)).save(first)
    Image.new("RGB", (128, 72), (180, 70, 52)).save(second)
    expected_bytes = first.read_bytes()
    prompt = tmp_path / "integration.txt"
    prompt.write_text("Exaggerate both expressions; render no text.", encoding="utf-8")
    captured: dict[str, object] = {}

    class FakeImages:
        def edit(self, **kwargs):
            captured.update(kwargs)
            assert all(not handle.closed for handle in kwargs["image"])
            return SimpleNamespace(
                data=[SimpleNamespace(b64_json=base64.b64encode(expected_bytes).decode())]
            )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **_: SimpleNamespace(images=FakeImages()),
    )
    settings = Settings(
        root=tmp_path,
        openai_api_key="test-key",
        thumbnail_mode="hybrid",
        thumbnail_integration_prompt_file=prompt,
    )
    output = tmp_path / "integrated.png"

    result = _request_integrated_base([first, second], output, settings)

    assert result == output
    assert output.read_bytes() == expected_bytes
    assert captured["model"] == "gpt-image-2"
    assert captured["size"] == "1280x720"
    assert captured["prompt"] == "Exaggerate both expressions; render no text."
    assert len(captured["image"]) == 2


def test_frame_quality_rejects_black_frames_and_keeps_visible_action(tmp_path: Path):
    dark = tmp_path / "dark.jpg"
    Image.new("RGB", (640, 360), (5, 7, 9)).save(dark)

    visible = tmp_path / "visible.jpg"
    action = Image.new("RGB", (640, 360), (80, 150, 220))
    draw = ImageDraw.Draw(action)
    for x in range(0, 640, 32):
        draw.rectangle((x, 0, x + 15, 359), fill=(245, 220, 40))
    draw.ellipse((210, 60, 450, 350), fill=(28, 32, 55), outline=(255, 255, 255), width=8)
    action.save(visible)

    assert _frame_quality(dark, 1).usable is False
    assert _frame_quality(visible, 2).usable is True


def test_subject_box_is_bounded_and_crops_the_source():
    source = Image.new("RGB", (1000, 500), (20, 40, 80))
    box = _bounded_box([20, 10, 60, 90])

    assert box == (20, 10, 60, 90)
    assert _crop_percent(source, box, padding_percent=0).size == (400, 400)
    assert _bounded_box([50, 50, 51, 52]) == (0, 0, 100, 100)


def test_subject_box_expansion_prevents_overly_tight_character_crops():
    left, top, right, bottom = _expanded_subject_box([35, 20, 55, 65])

    assert right - left >= 45
    assert bottom - top >= 65
    assert left <= 35 < 55 <= right
    assert top <= 20 < 65 <= bottom


def test_cutout_visibility_rejects_dark_secondary():
    dark = Image.new("RGBA", (200, 200), (2, 3, 4, 255))
    visible = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(visible).ellipse((30, 20, 170, 195), fill=(75, 150, 235, 255))

    assert _cutout_is_usable(dark) is False
    assert _cutout_is_usable(visible) is True


def test_cutout_preparation_can_fill_a_larger_foreground_slot():
    prepared = _prepare_cutout(_cutout((200, 300), (180, 90, 60)), (400, 600))

    assert prepared.height == 600
    assert prepared.width > 200


def test_face_focus_removes_distant_interface_artifacts():
    cutout = Image.new("RGBA", (1000, 600), (0, 0, 0, 0))
    draw = ImageDraw.Draw(cutout)
    draw.rounded_rectangle((180, 170, 560, 599), radius=80, fill=(30, 95, 190, 255))
    draw.ellipse((300, 55, 440, 215), fill=(220, 145, 115, 255))
    draw.rectangle((540, 250, 960, 285), fill=(25, 90, 210, 180))

    focused = _focus_cutout_on_face(cutout)

    assert focused.width < cutout.width
    assert focused.height <= cutout.height
