from pathlib import Path
from types import SimpleNamespace

from resumen2 import sheets as sheets_module
from resumen2.config import Settings
from resumen2.sheets import GoogleSheetQueue, SHEET_HEADERS, spreadsheet_id


class _Execute:
    def __init__(self, payload):
        self.payload = payload

    def execute(self):
        return self.payload


class _Values:
    def __init__(self, rows):
        self.rows = rows

    def get(self, **_kwargs):
        return _Execute({"values": self.rows})

    def update(self, *, range, body, **_kwargs):
        row_number = int(range.split("!A", 1)[1].split(":", 1)[0])
        while len(self.rows) < row_number:
            self.rows.append([])
        self.rows[row_number - 1] = list(body["values"][0])
        return _Execute({})

    def append(self, *, body, **_kwargs):
        self.rows.extend(body["values"])
        return _Execute({})


class _Spreadsheets:
    def __init__(self, rows):
        self.resource = _Values(rows)

    def values(self):
        return self.resource


class _Service:
    def __init__(self, rows):
        self.resource = _Spreadsheets(rows)

    def spreadsheets(self):
        return self.resource


def test_spreadsheet_id_accepts_url_or_id():
    assert spreadsheet_id("abc_123") == "abc_123"
    assert spreadsheet_id("https://docs.google.com/spreadsheets/d/abc_123/edit") == "abc_123"


def test_queue_claims_pending_rows_and_marks_status(tmp_path: Path):
    rows = [
        list(SHEET_HEADERS),
        ["https://example.com/one", "", "", "", "", "", "", ""],
        ["https://example.com/done", "done"],
        ["https://example.com/retry", "retry", "", "", "", "", "", "2"],
    ]
    queue = GoogleSheetQueue(_Service(rows), "sheet-id", "Sheet1")

    pending = queue.pending_rows(limit=None)
    assert [row.row_number for row in pending] == [2, 4]
    assert queue.claim(pending[0]) is True
    assert rows[1][1] == "processing"
    assert rows[1][7] == "1"

    queue.mark_error(2, RuntimeError("temporary failure"))
    assert rows[1][1] == "error"
    assert rows[1][6] == "temporary failure"


def test_append_urls_preserves_order_and_skips_duplicates():
    rows = [
        list(SHEET_HEADERS),
        ["https://example.com/existing", "done"],
    ]
    queue = GoogleSheetQueue(_Service(rows), "sheet-id", "Sheet1")

    added = queue.append_urls(
        [
            "https://example.com/existing",
            "https://example.com/new",
            "https://example.com/new",
        ]
    )

    assert added == 1
    assert rows[-1][0] == "https://example.com/new"
    assert rows[-1][1] == "pending"


def test_sheet_batch_processes_all_pending_rows_without_repeating_done(
    tmp_path: Path, monkeypatch
):
    rows = [
        list(SHEET_HEADERS),
        ["https://example.com/one", ""],
        ["https://example.com/already-done", "done"],
        ["https://example.com/two", "pending"],
    ]
    service = _Service(rows)
    monkeypatch.setattr(sheets_module, "_sheets_service", lambda _settings: service)
    processed = []

    def fake_pipeline(options, _settings):
        processed.append(options.source)
        return SimpleNamespace(
            job_dir=tmp_path / options.source.rsplit("/", 1)[-1],
            youtube_url=f"https://youtu.be/{len(processed)}",
        )

    monkeypatch.setattr(sheets_module, "run_automatic_pipeline", fake_pipeline)
    settings = Settings(
        root=tmp_path,
        google_sheets_spreadsheet_id="sheet-id",
        google_sheets_worksheet="Sheet1",
    )

    report = sheets_module.run_sheet_batch(settings, limit=0)

    assert report.selected == 2
    assert report.completed == 2
    assert report.failed == 0
    assert processed == ["https://example.com/one", "https://example.com/two"]
    assert rows[1][1] == "done"
    assert rows[2][1] == "done"
    assert rows[3][1] == "done"
