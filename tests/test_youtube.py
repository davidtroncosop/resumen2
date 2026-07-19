import json
from pathlib import Path

import pytest

from resumen2 import youtube as youtube_module
from resumen2.config import Settings
from resumen2.errors import ApiError, ConfigurationError
from resumen2.metadata import VideoMetadata
from resumen2.youtube import (
    YouTubeUploadResult,
    YouTubeVideoState,
    _validated_title,
    update_job_title,
    update_video_visibility,
    upload_job,
    upload_with_status,
    verify_video_availability,
)


def _metadata() -> VideoMetadata:
    return VideoMetadata(
        title="Test title",
        description="Test description",
        tags=("anime recap",),
        hook="TEST HOOK",
    )


class _Videos:
    def insert(self, **_kwargs):
        return object()


class _YouTube:
    def videos(self):
        return _Videos()


def test_thumbnail_failure_does_not_turn_upload_into_failure(
    tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "video.mp4"
    thumbnail = tmp_path / "thumbnail.jpg"
    video.write_bytes(b"video")
    thumbnail.write_bytes(b"image")
    monkeypatch.setattr(youtube_module, "_service", lambda _settings: _YouTube())
    monkeypatch.setattr(youtube_module, "_resumable", lambda _request: {"id": "video-123"})
    monkeypatch.setattr(
        youtube_module,
        "_set_thumbnail",
        lambda _youtube, _video_id, _thumbnail: False,
    )

    result = upload_with_status(video, thumbnail, _metadata(), Settings(root=tmp_path))

    assert result.video_id == "video-123"
    assert result.thumbnail_status == "failed"


def test_upload_job_reuses_recorded_video_without_duplicate(
    tmp_path: Path, monkeypatch
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"youtube_id": "existing-123"}), encoding="utf-8")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("No debe volver a subir un trabajo registrado")

    monkeypatch.setattr(youtube_module, "upload_with_status", fail_if_called)
    monkeypatch.setattr(
        youtube_module,
        "fetch_video_state",
        lambda _video_id, _settings: YouTubeVideoState(
            exists=True,
            upload_status="processed",
            processing_status="succeeded",
        ),
    )

    video_id = upload_job(tmp_path, Settings(root=tmp_path))

    assert video_id == "existing-123"


def test_upload_job_prefers_synced_video_and_records_result(
    tmp_path: Path, monkeypatch
) -> None:
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    final = video_dir / "final.mp4"
    synced = video_dir / "final-synced.mp4"
    final.write_bytes(b"base")
    synced.write_bytes(b"synced")
    credentials = tmp_path / "client_secrets.json"
    credentials.write_text("{}", encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "title": "Test title",
                "description": "Description",
                "tags": ["anime"],
                "hook": "HOOK",
            }
        ),
        encoding="utf-8",
    )
    uploaded = []

    def fake_upload(video, _thumbnail, _metadata_value, _settings):
        uploaded.append(video)
        return YouTubeUploadResult("new-123", "not_requested")

    monkeypatch.setattr(youtube_module, "upload_with_status", fake_upload)
    monkeypatch.setattr(
        youtube_module,
        "wait_for_processing",
        lambda _video_id, _settings: YouTubeVideoState(
            exists=True,
            upload_status="processed",
            processing_status="succeeded",
        ),
    )
    settings = Settings(root=tmp_path, youtube_client_secrets_file=credentials)

    video_id = upload_job(tmp_path, settings)

    stored = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert video_id == "new-123"
    assert uploaded == [synced]
    assert stored["youtube_id"] == "new-123"
    assert stored["youtube_uploaded_video"] == str(synced)
    assert stored["youtube_processing_status"] == "succeeded"


def test_upload_job_reports_a_recorded_video_that_disappeared(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"youtube_id": "deleted-123"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        youtube_module,
        "fetch_video_state",
        lambda _video_id, _settings: YouTubeVideoState(exists=False),
    )

    with pytest.raises(ApiError, match="ya no existe"):
        upload_job(tmp_path, Settings(root=tmp_path))


def test_upload_job_archives_a_missing_id_before_reupload(
    tmp_path: Path, monkeypatch
) -> None:
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    (video_dir / "final-synced.mp4").write_bytes(b"synced")
    credentials = tmp_path / "client_secrets.json"
    credentials.write_text("{}", encoding="utf-8")
    (tmp_path / "metadata.json").write_text(
        json.dumps(_metadata().as_dict()), encoding="utf-8"
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "youtube_id": "missing-123",
                "youtube_url": "https://youtu.be/missing-123",
                "youtube_upload_status": "missing",
                "youtube_processing_status": "missing",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        youtube_module,
        "fetch_video_state",
        lambda video_id, _settings: YouTubeVideoState(exists=video_id != "missing-123"),
    )
    monkeypatch.setattr(
        youtube_module,
        "upload_with_status",
        lambda *_args: YouTubeUploadResult("replacement-456", "not_requested"),
    )
    monkeypatch.setattr(
        youtube_module,
        "wait_for_processing",
        lambda *_args, **_kwargs: YouTubeVideoState(
            exists=True,
            upload_status="processed",
            processing_status="succeeded",
            privacy_status="private",
        ),
    )

    video_id = upload_job(
        tmp_path,
        Settings(root=tmp_path, youtube_client_secrets_file=credentials),
        reupload_missing=True,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert video_id == "replacement-456"
    assert manifest["youtube_previous_uploads"][0]["youtube_id"] == "missing-123"
    assert manifest["youtube_id"] == "replacement-456"
    assert manifest["youtube_processing_status"] == "succeeded"


class _Execute:
    def __init__(self, payload):
        self.payload = payload

    def execute(self):
        return self.payload


class _VisibilityVideos:
    def __init__(self):
        self.updated_body = None

    def list(self, *, part, id):
        assert id == "video-123"
        if part == "status":
            return _Execute(
                {
                    "items": [
                        {
                            "status": {
                                "uploadStatus": "processed",
                                "privacyStatus": "private",
                                "license": "youtube",
                                "embeddable": True,
                                "publicStatsViewable": True,
                                "selfDeclaredMadeForKids": False,
                                "containsSyntheticMedia": True,
                            }
                        }
                    ]
                }
            )
        return _Execute(
            {
                "items": [
                    {
                        "status": {
                            "uploadStatus": "processed",
                            "privacyStatus": "public",
                        },
                        "processingDetails": {"processingStatus": "succeeded"},
                    }
                ]
            }
        )

    def update(self, *, part, body):
        assert part == "status"
        self.updated_body = body
        return _Execute(
            {
                "id": "video-123",
                "status": {"uploadStatus": "processed", "privacyStatus": "public"},
            }
        )


class _VisibilityYouTube:
    def __init__(self):
        self.video_resource = _VisibilityVideos()

    def videos(self):
        return self.video_resource


def test_visibility_update_preserves_other_mutable_status_fields(
    tmp_path: Path, monkeypatch
) -> None:
    youtube = _VisibilityYouTube()
    monkeypatch.setattr(youtube_module, "_service", lambda _settings: youtube)

    state = update_video_visibility("video-123", "public", Settings(root=tmp_path))

    assert state.ready is True
    assert state.privacy_status == "public"
    assert youtube.video_resource.updated_body == {
        "id": "video-123",
        "status": {
            "privacyStatus": "public",
            "license": "youtube",
            "embeddable": True,
            "publicStatsViewable": True,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }


class _OEmbedResponse:
    status_code = 200


class _OEmbedSession:
    def __init__(self):
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append((url, params, timeout))
        return _OEmbedResponse()


def test_public_link_verification_checks_api_and_anonymous_oembed(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        youtube_module,
        "fetch_video_state",
        lambda *_args: YouTubeVideoState(
            exists=True,
            upload_status="processed",
            processing_status="succeeded",
            privacy_status="public",
        ),
    )
    session = _OEmbedSession()

    state = verify_video_availability(
        "video-123",
        "public",
        Settings(root=tmp_path),
        timeout_seconds=0,
        session=session,
    )

    assert state.ready is True
    assert session.calls[0][1]["url"].endswith("video-123")


def test_youtube_title_validation_enforces_platform_limit() -> None:
    assert _validated_title("  A   valid title  ") == "A valid title"
    with pytest.raises(ConfigurationError, match="maximo de 100"):
        _validated_title("x" * 101)


def test_update_job_title_changes_local_metadata_before_upload(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "title": "Old title",
                "description": "Description",
                "tags": ["anime"],
                "hook": "HOOK",
            }
        ),
        encoding="utf-8",
    )

    update_job_title(tmp_path, "Translated source title", Settings(root=tmp_path))

    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert metadata["title"] == "Translated source title"
    assert manifest["youtube_title"] == "Translated source title"
