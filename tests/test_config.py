from pathlib import Path

from resumen2.config import Settings


def test_settings_load_relative_paths(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "OUTPUT_DIR=build-output\n"
        "THUMBNAIL_PROMPT_FILE=prompts/custom.txt\n"
        "DYNAMIC_CUTS=false\n"
        "MINIMAX_API_KEY=top-secret\n"
        "MINIMAX_VIDEO_ENABLED=false\n"
        "YOUTUBE_TAGS=one, two,three\n",
        encoding="utf-8",
    )
    for name in ("OUTPUT_DIR", "THUMBNAIL_PROMPT_FILE", "DYNAMIC_CUTS", "YOUTUBE_TAGS"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.load(root=tmp_path, env_file=env_file)

    assert settings.output_dir == tmp_path / "build-output"
    assert settings.thumbnail_prompt_file == tmp_path / "prompts/custom.txt"
    assert settings.thumbnail_frame_count == 72
    assert settings.thumbnail_background_model == "isnet-anime"
    assert settings.dynamic_cuts is False
    assert settings.minimax_api_key == "top-secret"
    assert settings.minimax_video_enabled is False
    assert settings.minimax_max_video_clips_per_job == 0
    assert "top-secret" not in repr(settings)
    assert settings.youtube_tags == ("one", "two", "three")
