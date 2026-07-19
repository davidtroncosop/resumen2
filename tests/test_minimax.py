from pathlib import Path

import pytest

from resumen2.config import Settings
from resumen2.errors import ConfigurationError
from resumen2.minimax import TOKEN_PLAN_REMAINS_URL, fetch_token_plan_status


class _Response:
    status_code = 200

    def json(self):
        return {
            "model_remains": [
                {
                    "model_name": "general",
                    "current_interval_status": 1,
                    "current_weekly_status": 1,
                    "current_interval_remaining_percent": 100,
                    "current_weekly_remaining_percent": 96,
                },
                {
                    "model_name": "video",
                    "current_interval_status": 3,
                    "current_weekly_status": 3,
                    "current_interval_total_count": 0,
                    "current_interval_usage_count": 0,
                    "current_interval_remaining_percent": 100,
                    "current_weekly_remaining_percent": 100,
                },
            ],
            "base_resp": {"status_code": 0, "status_msg": "success"},
        }


class _Session:
    def __init__(self):
        self.calls = []

    def get(self, url, *, headers, timeout):
        self.calls.append((url, headers, timeout))
        return _Response()


def test_fetch_token_plan_status_detects_basic_plan_without_video(tmp_path: Path) -> None:
    settings = Settings(root=tmp_path, minimax_api_key="secret")
    session = _Session()

    status = fetch_token_plan_status(settings, session=session)

    assert status.model("general").included is True
    assert status.model("video").included is False
    assert status.video_included is False
    assert session.calls[0][0] == TOKEN_PLAN_REMAINS_URL
    assert session.calls[0][1]["Authorization"] == "Bearer secret"
    assert session.calls[0][2] == 30


def test_fetch_token_plan_status_requires_key(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="MINIMAX_API_KEY"):
        fetch_token_plan_status(Settings(root=tmp_path), session=_Session())


def test_settings_rejects_automatic_video_without_hard_limit(tmp_path: Path) -> None:
    settings = Settings(
        root=tmp_path,
        groq_api_key="groq",
        fish_audio_api_key="fish",
        fish_audio_voice_id="voice",
        minimax_api_key="minimax",
        minimax_video_enabled=True,
        minimax_max_video_clips_per_job=0,
    )

    with pytest.raises(ConfigurationError, match="limite positivo"):
        settings.validate(thumbnails=False)
