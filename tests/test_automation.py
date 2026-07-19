import json
from pathlib import Path

import pytest

from resumen2 import automation as automation_module
from resumen2.automation import AutomationOptions, run_automatic_pipeline
from resumen2.config import Settings
from resumen2.errors import ApiError
from resumen2.metadata import VideoMetadata
from resumen2.pipeline import PipelineResult
from resumen2.youtube import YouTubeVideoState


def _metadata() -> VideoMetadata:
    return VideoMetadata(
        title="English anime title",
        description="Description",
        tags=("anime recap",),
        hook="NO ONE SAW IT COMING",
    )


def _write_base_job(job_dir: Path, *, synced: bool) -> PipelineResult:
    (job_dir / "video").mkdir(parents=True, exist_ok=True)
    (job_dir / "source").mkdir(parents=True, exist_ok=True)
    (job_dir / "audio" / "source_chunks").mkdir(parents=True, exist_ok=True)
    (job_dir / "thumbnails").mkdir(parents=True, exist_ok=True)
    source = job_dir / "source" / "video.mp4"
    base = job_dir / "video" / "final.mp4"
    thumbnail = job_dir / "thumbnails" / "selected-thumbnail.jpg"
    source.write_bytes(b"source")
    base.write_bytes(b"base")
    thumbnail.write_bytes(b"thumbnail")
    (job_dir / "audio" / "source_chunks" / "audio-0001.flac").write_bytes(b"audio")
    (job_dir / "metadata.json").write_text(
        json.dumps(_metadata().as_dict()), encoding="utf-8"
    )
    (job_dir / "manifest.json").write_text(
        json.dumps({"status": "complete", "source_video": str(source)}),
        encoding="utf-8",
    )
    if synced:
        synced_video = job_dir / "video" / "final-synced.mp4"
        synced_video.write_bytes(b"synced")
        (job_dir / "sync").mkdir()
        (job_dir / "sync" / "manifest.json").write_text(
            json.dumps({"status": "complete", "output": str(synced_video)}),
            encoding="utf-8",
        )
    return PipelineResult(job_dir, base, thumbnail, _metadata())


def _settings(tmp_path: Path) -> Settings:
    credentials = tmp_path / "client_secrets.json"
    credentials.write_text("{}", encoding="utf-8")
    return Settings(
        root=tmp_path,
        groq_api_key="groq",
        openai_api_key="openai",
        fish_audio_api_key="fish",
        fish_audio_voice_id="voice",
        youtube_client_secrets_file=credentials,
        output_dir=tmp_path / "output",
        minimum_free_space_gb=0,
    )


def _ready(privacy: str) -> YouTubeVideoState:
    return YouTubeVideoState(
        exists=True,
        upload_status="processed",
        processing_status="succeeded",
        privacy_status=privacy,
    )


def test_auto_resume_skips_finished_video_stages_and_publishes(
    tmp_path: Path, monkeypatch
) -> None:
    job_dir = tmp_path / "job"
    _write_base_job(job_dir, synced=True)
    manifest_path = job_dir / "manifest.json"
    stale_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stale_manifest["error"] = "previous transient failure"
    manifest_path.write_text(json.dumps(stale_manifest), encoding="utf-8")
    settings = _settings(tmp_path)
    calls: dict[str, object] = {}

    monkeypatch.setattr(automation_module, "preflight_automation", lambda *_args: None)
    monkeypatch.setattr(
        automation_module,
        "run_pipeline",
        lambda *_args, **_kwargs: pytest.fail("No debe repetir el pipeline base"),
    )
    monkeypatch.setattr(
        automation_module,
        "synchronize_job",
        lambda *_args, **_kwargs: pytest.fail("No debe repetir la sincronizacion"),
    )

    def fake_upload(job, upload_settings, **kwargs):
        calls["upload_job"] = job
        calls["upload_privacy"] = upload_settings.youtube_privacy_status
        calls["upload_options"] = kwargs
        return "video-123"

    def fake_visibility(job, visibility, _settings):
        calls["visibility"] = (job, visibility)
        return _ready(visibility)

    def fake_verify(video_id, visibility, _settings, **kwargs):
        calls["verification"] = (video_id, visibility, kwargs)
        return _ready(visibility)

    monkeypatch.setattr(automation_module, "upload_job", fake_upload)
    monkeypatch.setattr(
        automation_module, "fetch_video_state", lambda *_args: _ready("private")
    )
    monkeypatch.setattr(automation_module, "update_job_visibility", fake_visibility)
    monkeypatch.setattr(automation_module, "verify_video_availability", fake_verify)

    result = run_automatic_pipeline(
        AutomationOptions(
            source="https://www.youtube.com/watch?v=test",
            visibility="public",
            resume_dir=job_dir,
            processing_timeout_seconds=42,
            link_timeout_seconds=17,
        ),
        settings,
    )

    assert result.youtube_id == "video-123"
    assert result.visibility == "public"
    assert calls["upload_privacy"] == "private"
    assert calls["upload_options"] == {
        "reupload_missing": True,
        "processing_timeout_seconds": 42,
    }
    assert calls["visibility"] == (job_dir, "public")
    assert calls["verification"] == (
        "video-123",
        "public",
        {"timeout_seconds": 17},
    )
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "error" not in manifest
    assert manifest["youtube_link_verified"] is True
    assert manifest["automation"]["status"] == "complete"
    assert set(manifest["automation"]["stages"]) == {
        "base_pipeline",
        "scene_sync",
        "youtube_upload",
        "visibility",
        "verification",
    }


def test_auto_uses_private_upload_even_when_final_visibility_is_public(
    tmp_path: Path, monkeypatch
) -> None:
    job_dir = tmp_path / "new-job"
    settings = _settings(tmp_path)
    calls: dict[str, object] = {}
    monkeypatch.setattr(automation_module, "preflight_automation", lambda *_args: None)
    monkeypatch.setattr(automation_module, "_new_job_dir", lambda *_args: job_dir)

    def fake_pipeline(options, pipeline_settings):
        calls["pipeline_options"] = options
        calls["keep_source"] = pipeline_settings.keep_source_video
        return _write_base_job(job_dir, synced=False)

    def fake_sync(job, _settings, **kwargs):
        calls["sync"] = (job, kwargs)
        output = job / "video" / "final-synced.mp4"
        output.write_bytes(b"synced")
        return output

    def fake_upload(job, upload_settings, **_kwargs):
        calls["upload_privacy"] = upload_settings.youtube_privacy_status
        return "new-123"

    monkeypatch.setattr(automation_module, "run_pipeline", fake_pipeline)
    monkeypatch.setattr(automation_module, "synchronize_job", fake_sync)
    monkeypatch.setattr(automation_module, "upload_job", fake_upload)
    monkeypatch.setattr(
        automation_module, "fetch_video_state", lambda *_args: _ready("private")
    )
    monkeypatch.setattr(
        automation_module,
        "update_job_visibility",
        lambda _job, visibility, _settings: _ready(visibility),
    )
    monkeypatch.setattr(
        automation_module,
        "verify_video_availability",
        lambda _id, visibility, _settings, **_kwargs: _ready(visibility),
    )

    result = run_automatic_pipeline(
        AutomationOptions(
            source="https://www.youtube.com/watch?v=fresh",
            visibility="public",
            target_seconds=55,
            workers=2,
        ),
        settings,
    )

    assert calls["pipeline_options"].upload is False
    assert calls["pipeline_options"].resume_dir == job_dir
    assert calls["keep_source"] is True
    assert calls["sync"] == (job_dir, {"target_seconds": 55, "workers": 2})
    assert calls["upload_privacy"] == "private"
    assert result.video == job_dir / "video" / "final-synced.mp4"


def test_auto_records_the_failed_stage_for_safe_resume(tmp_path: Path, monkeypatch) -> None:
    job_dir = tmp_path / "job"
    _write_base_job(job_dir, synced=True)
    settings = _settings(tmp_path)
    monkeypatch.setattr(automation_module, "preflight_automation", lambda *_args: None)
    monkeypatch.setattr(automation_module, "upload_job", lambda *_args, **_kwargs: "video")
    monkeypatch.setattr(
        automation_module,
        "fetch_video_state",
        lambda *_args: YouTubeVideoState(
            exists=True,
            upload_status="uploaded",
            processing_status="processing",
            privacy_status="private",
        ),
    )

    with pytest.raises(ApiError, match="no termino de procesarla"):
        run_automatic_pipeline(
            AutomationOptions(source="https://example.com/video", resume_dir=job_dir),
            settings,
        )

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["automation"]["status"] == "failed"
    assert manifest["automation"]["stages"]["youtube_upload"]["status"] == "failed"
