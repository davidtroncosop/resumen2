from resumen2.sync import SyncBlock, TimedSegment, _block_filter, build_blocks


def test_build_blocks_merges_a_short_tail() -> None:
    timed = [
        (
            0.0,
            80.0,
            [
                TimedSegment(0.0, 35.0, "First."),
                TimedSegment(35.0, 65.0, "Second."),
                TimedSegment(65.0, 80.0, "Third."),
            ],
        )
    ]

    blocks = build_blocks(timed, 60.0)

    assert len(blocks) == 1
    assert blocks[0].source_start == 0.0
    assert blocks[0].source_end == 80.0
    assert blocks[0].text == "First. Second. Third."


def test_block_filter_uses_moderate_speed_when_possible() -> None:
    block = SyncBlock(
        index=1,
        source_start=0.0,
        source_end=60.0,
        text="Narration.",
        audio_duration=60.0,
        visual_start=0.0,
        visual_end=60.0,
    )

    lines = _block_filter(block)

    assert block.mode == "speed"
    assert block.speed == 1.0
    assert len(lines) == 1


def test_block_filter_repeats_footage_instead_of_freezing() -> None:
    block = SyncBlock(
        index=2,
        source_start=0.0,
        source_end=60.0,
        text="Narration.",
        audio_duration=70.0,
        visual_start=0.0,
        visual_end=60.0,
    )

    lines = _block_filter(block)

    assert block.mode == "extend"
    assert block.extended_seconds > 0
    assert any("concat=n=2" in line for line in lines)
    assert all("stop_mode=clone" not in line for line in lines)
