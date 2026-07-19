from resumen2.transcription import _can_split_after


def test_timed_out_message_enables_smaller_audio_fallback() -> None:
    assert _can_split_after(RuntimeError("Request timed out.")) is True
