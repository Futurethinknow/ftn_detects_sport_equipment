"""Retry cap for the work queue and the validation backfill (fake cursor, no DB)."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from ftn_detects_sport_equipment import validation_backfill, worker
from ftn_detects_sport_equipment.config import SportEquipmentConfig


class FakeCursor:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, Any]] = []

    def execute(self, sql: str, params: Any = None) -> None:
        self.calls.append((" ".join(sql.split()), params))

    def fetchall(self) -> list[tuple]:
        return self.rows


def _fake_db(monkeypatch: pytest.MonkeyPatch, module: Any, cursor: FakeCursor) -> None:
    @contextmanager
    def get_cursor():
        yield cursor

    monkeypatch.setattr(module.db, "get_cursor", get_cursor)


def test_fail_batch_gives_up_after_max_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SportEquipmentConfig(max_attempts=3)
    cursor = FakeCursor([(1, 3), (2, 1)])
    _fake_db(monkeypatch, worker, cursor)

    assert worker.fail_batch(cfg, {1: "sam3 boom", 2: "timeout"}, "w1") == 1

    sql = [call[0] for call in cursor.calls]
    processed = [call for call in cursor.calls if call[0].startswith("INSERT INTO detections.sport_equipment_processed")]
    assert len(processed) == 1 and processed[0][1][:2] == (1, "failed")
    assert "gave up after 3 attempts: sam3 boom" in processed[0][1][2]
    assert any(s.startswith("DELETE FROM detections.sport_equipment_work_queue") for s in sql)
    released = [call for call in cursor.calls if "last_error" in call[0]]
    assert [call[1][1] for call in released] == [2] and released[0][1][0] == "timeout"


def test_fail_items_marks_exhausted_items_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SportEquipmentConfig(max_attempts=2)
    cursor = FakeCursor([(10,)])
    _fake_db(monkeypatch, validation_backfill, cursor)
    released: list[list[int]] = []
    monkeypatch.setattr(validation_backfill, "release_items", lambda ids, name: released.append(ids))

    assert validation_backfill.fail_items(cfg, {10: "qwen_error", 11: "download"}, "v1") == 1

    failed = [call for call in cursor.calls if "color_validation_status = 'failed'" in call[0]]
    assert len(failed) == 1 and failed[0][1][1] == 10
    assert released == [[11]]


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError):
        SportEquipmentConfig(max_attempts=0)


def test_lease_heartbeat_renews_only_this_workers_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    cursor = FakeCursor([])
    _fake_db(monkeypatch, worker, cursor)

    class OneTickEvent:
        """Lets the renew loop run exactly one tick, then stops it."""

        def __init__(self) -> None:
            self.ticks = 0

        def wait(self, timeout: float) -> bool:
            self.ticks += 1
            return self.ticks > 1

        def set(self) -> None:
            pass

    # Swap only the worker module's view of threading; Thread itself still uses the real Event.
    monkeypatch.setattr(worker, "threading", SimpleNamespace(Event=OneTickEvent, Thread=threading.Thread))
    with worker.lease_heartbeat(SportEquipmentConfig(claim_timeout_minutes=3), [5, 6], "w1"):
        pass

    assert cursor.calls == [(
        "UPDATE detections.sport_equipment_work_queue SET claimed_at = NOW() WHERE image_id = ANY(%s) AND claimed_by = %s",
        ([5, 6], "w1"),
    )]
