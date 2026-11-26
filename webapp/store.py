"""
webapp/store.py

Local analytics event store for the demo web UI — SQLite, independent
of src/utils/sql_client.py (whose schema is Station 1's audit-specific
table and only ever logs PASS). This store instead captures EVERY
decision (PASS and FAIL) returned by either pipeline's process_frame()
while a video streams through the web UI, because the Overview/
Analytics pages need real success AND failure counts to chart —
something neither pipeline's own audit trail provides by itself
(Station 1's `event_repository` is PASS-only by design; Station 2's
event log needs Mongo actually running). webapp/app.py disables both
pipelines' own event_repository for the web demo and calls this module
directly from the streaming loop instead, one row per returned event.

"Batch"/outcome charting (product decision, not derivable from the
pipelines alone):
  - Mixing (Station 2): one SequenceEvent from the pipeline already IS
    one batch — src/pipeline/sequence_gate.py enforces first_color then
    second_color before it ever resolves PASS/FAIL. One row here per
    SequenceEvent, one batch per row: see `mixing_batches`.
  - Weighing (Station 1): there are no colored plates and no pairing to
    reconstruct — src/pipeline/weighing_station.py's WeighingEvent
    already carries one complete outcome per plate placement (PASS the
    moment a reading lands within tolerance of a target, FAIL once the
    plate is removed without ever landing in tolerance) and a
    `batch_complete` flag on the PASS that fills every configured
    target's required count (e.g. two ~10.0 + two ~69.0 readings, any
    order). Every row here already IS one such outcome, same as
    mixing_batches — see `weighing_batches`. `batch_complete` is stored
    but not currently charted; it's there for a future "batches
    completed" stat without another schema change.

Timestamps are stored as local-naive ISO strings, converted from each
event's UTC-aware datetime — both pipelines timestamp with
datetime.now(timezone.utc) even when replaying a recorded video (see
src/reading/display_reader.py, src/pipeline/pour_sequence_station.py),
so a demo run's events land on "now", and day/hour bucketing here is
plain string slicing against the wall-clock day a demo operator is
actually looking at, not UTC.
"""
from __future__ import annotations

import sqlite3
import threading
from calendar import monthrange
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "analytics.db"

_lock = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS weighing_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    detected_weight REAL,
    target_weight REAL,
    batch_complete INTEGER NOT NULL DEFAULT 0,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_weighing_ts ON weighing_events(ts);

CREATE TABLE IF NOT EXISTS pour_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    first_pour_class TEXT,
    second_pour_class TEXT,
    reason TEXT,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pour_ts ON pour_events(ts);

-- One row per minute from webapp/system_metrics.py. fps_* are NULL for
-- minutes Station 2 wasn't running, so they drop out of AVG().
CREATE TABLE IF NOT EXISTS system_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    fps_avg REAL,
    fps_min REAL,
    mem_percent REAL NOT NULL,
    mem_used_mb REAL NOT NULL,
    swap_percent REAL NOT NULL,
    station_rss_mb REAL,
    cpu_percent REAL NOT NULL,
    cpu_temp_c REAL
);
CREATE INDEX IF NOT EXISTS idx_system_metrics_ts ON system_metrics(ts);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with _lock, closing(_connect()) as conn:
        conn.executescript(_SCHEMA)
        conn.commit()


def _local_iso(dt: datetime) -> str:
    """Converts an aware (or already-local-naive) datetime to a
    sortable 'YYYY-MM-DD HH:MM:SS' string in the machine's local time —
    string slicing on this directly yields the calendar day (first 10
    chars) or hour (chars 11-13) a local operator would recognize."""
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt.isoformat(sep=" ", timespec="seconds")


def record_weighing_event(
    run_id: str,
    decision: str,
    detected_weight: float | None,
    target_weight: float | None,
    batch_complete: bool,
    timestamp: datetime,
) -> None:
    with _lock, closing(_connect()) as conn:
        conn.execute(
            "INSERT INTO weighing_events "
            "(run_id, decision, detected_weight, target_weight, batch_complete, ts) VALUES (?,?,?,?,?,?)",
            (run_id, decision, detected_weight, target_weight, int(batch_complete), _local_iso(timestamp)),
        )
        conn.commit()


def record_pour_event(
    run_id: str,
    decision: str,
    first_pour_class: str | None,
    second_pour_class: str | None,
    reason: str | None,
    timestamp: datetime,
) -> None:
    with _lock, closing(_connect()) as conn:
        conn.execute(
            "INSERT INTO pour_events "
            "(run_id, decision, first_pour_class, second_pour_class, reason, ts) VALUES (?,?,?,?,?,?)",
            (run_id, decision, first_pour_class, second_pour_class, reason, _local_iso(timestamp)),
        )
        conn.commit()


def _fetch_weighing(start: datetime, end: datetime) -> list[sqlite3.Row]:
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT decision, batch_complete, ts FROM weighing_events WHERE ts >= ? AND ts < ? ORDER BY ts ASC",
            (_local_iso(start), _local_iso(end)),
        )
        return cur.fetchall()


def _fetch_pour(start: datetime, end: datetime) -> list[sqlite3.Row]:
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT decision, ts FROM pour_events WHERE ts >= ? AND ts < ? ORDER BY ts ASC",
            (_local_iso(start), _local_iso(end)),
        )
        return cur.fetchall()


def weighing_batches(start: datetime, end: datetime) -> list[dict]:
    """Every Station 1 WeighingEvent (PASS or FAIL) already IS one
    complete outcome for one plate placement -- no pairing/
    reconstruction needed (see module docstring). One dict per row:
    {"decision": "PASS"/"FAIL", "ts": ...}, same shape as
    `mixing_batches`."""
    rows = _fetch_weighing(start, end)
    return [{"decision": row["decision"], "ts": row["ts"]} for row in rows]


def mixing_batches(start: datetime, end: datetime) -> list[dict]:
    """Every Station 2 SequenceEvent already IS one batch — no pairing
    needed, unlike weighing_batches above."""
    rows = _fetch_pour(start, end)
    return [{"decision": row["decision"], "ts": row["ts"]} for row in rows]


def _empty_bucket() -> dict[str, int]:
    return {"success": 0, "fail": 0}


def _bucket_by_hour(batches: list[dict]) -> list[dict[str, int]]:
    buckets = [_empty_bucket() for _ in range(24)]
    for b in batches:
        hour = int(b["ts"][11:13])
        buckets[hour]["success" if b["decision"] == "PASS" else "fail"] += 1
    return buckets


def _bucket_by_day(batches: list[dict], day_keys: list[str]) -> list[dict[str, int]]:
    index = {day: i for i, day in enumerate(day_keys)}
    buckets = [_empty_bucket() for _ in day_keys]
    for b in batches:
        i = index.get(b["ts"][:10])
        if i is not None:
            buckets[i]["success" if b["decision"] == "PASS" else "fail"] += 1
    return buckets


def _totals(batches: list[dict]) -> tuple[int, int]:
    total = len(batches)
    success = sum(1 for b in batches if b["decision"] == "PASS")
    return total, success


def overview_stats(today: date) -> dict:
    """Today's snapshot for the Overview page: the three stat-card
    counts plus both stations' today-so-far hourly breakdowns."""
    start = datetime.combine(today, datetime.min.time())
    end = start + timedelta(days=1)
    w_batches = weighing_batches(start, end)
    m_batches = mixing_batches(start, end)
    w_total, w_success = _totals(w_batches)
    m_total, m_success = _totals(m_batches)
    return {
        "date": today.isoformat(),
        "batches": w_total + m_total,
        "successful_weighing": w_success,
        "successful_mixing": m_success,
        "weighing_hourly": _bucket_by_hour(w_batches),
        "mixing_hourly": _bucket_by_hour(m_batches),
    }


def _day_labels(days: list[date]) -> list[str]:
    return [d.strftime("%a %m/%d") for d in days]


HOUR_LABELS = [f"{h:02d}:00" for h in range(24)]


def _week_range(ref: date) -> tuple[date, date]:
    """Monday..Sunday week containing `ref`."""
    monday = ref - timedelta(days=ref.weekday())
    return monday, monday + timedelta(days=6)


def _month_range(ref: date) -> tuple[date, date]:
    last_day = monthrange(ref.year, ref.month)[1]
    return ref.replace(day=1), ref.replace(day=last_day)


def _average(buckets: list[dict[str, int]], divisor: int) -> list[dict[str, float]]:
    if divisor <= 0:
        return [_empty_bucket() for _ in buckets]
    return [
        {"success": round(b["success"] / divisor, 2), "fail": round(b["fail"] / divisor, 2)} for b in buckets
    ]


def analytics(
    range_: str,
    ref_date: date | None = None,
    mode: str = "daily",
    from_date: date | None = None,
    to_date: date | None = None,
) -> dict:
    """Flexible time-filtered breakdown for the Analytics page.

    Args:
        range_: "day", "week", "month", or "custom".
        ref_date: the reference date for "day"/"week"/"month" (defaults
            to today).
        mode: for "week"/"month" only — "daily" (one bucket per
            calendar day in range) or "hourly_avg" (24 hourly buckets,
            averaged across the days in range). Ignored for "day"
            (always hourly) and "custom" (always daily).
        from_date, to_date: the inclusive range for range_="custom".

    Returns a chart-ready shape shared by every range/mode combination:
    {"labels": [...], "weighing": {"success": [...], "fail": [...]},
     "mixing": {...}, "totals": {"batches", "successful_weighing",
     "successful_mixing"}}.
    """
    ref_date = ref_date or date.today()

    if range_ == "day":
        start = datetime.combine(ref_date, datetime.min.time())
        end = start + timedelta(days=1)
        labels = HOUR_LABELS
        w_buckets = _bucket_by_hour(weighing_batches(start, end))
        m_buckets = _bucket_by_hour(mixing_batches(start, end))
        w_batches = weighing_batches(start, end)
        m_batches = mixing_batches(start, end)

    elif range_ == "week":
        week_start, week_end = _week_range(ref_date)
        start = datetime.combine(week_start, datetime.min.time())
        end = datetime.combine(week_end, datetime.min.time()) + timedelta(days=1)
        w_batches = weighing_batches(start, end)
        m_batches = mixing_batches(start, end)
        if mode == "hourly_avg":
            labels = HOUR_LABELS
            w_buckets = _average(_bucket_by_hour(w_batches), 7)
            m_buckets = _average(_bucket_by_hour(m_batches), 7)
        else:
            days = [week_start + timedelta(days=i) for i in range(7)]
            labels = _day_labels(days)
            day_keys = [d.isoformat() for d in days]
            w_buckets = _bucket_by_day(w_batches, day_keys)
            m_buckets = _bucket_by_day(m_batches, day_keys)

    elif range_ == "month":
        month_start, month_end = _month_range(ref_date)
        start = datetime.combine(month_start, datetime.min.time())
        end = datetime.combine(month_end, datetime.min.time()) + timedelta(days=1)
        w_batches = weighing_batches(start, end)
        m_batches = mixing_batches(start, end)
        days_in_month = (month_end - month_start).days + 1
        if mode == "hourly_avg":
            labels = HOUR_LABELS
            w_buckets = _average(_bucket_by_hour(w_batches), days_in_month)
            m_buckets = _average(_bucket_by_hour(m_batches), days_in_month)
        else:
            days = [month_start + timedelta(days=i) for i in range(days_in_month)]
            labels = _day_labels(days)
            day_keys = [d.isoformat() for d in days]
            w_buckets = _bucket_by_day(w_batches, day_keys)
            m_buckets = _bucket_by_day(m_batches, day_keys)

    elif range_ == "custom":
        if from_date is None or to_date is None:
            raise ValueError("range='custom' requires from_date and to_date")
        if to_date < from_date:
            from_date, to_date = to_date, from_date
        start = datetime.combine(from_date, datetime.min.time())
        end = datetime.combine(to_date, datetime.min.time()) + timedelta(days=1)
        w_batches = weighing_batches(start, end)
        m_batches = mixing_batches(start, end)
        span_days = (to_date - from_date).days + 1
        days = [from_date + timedelta(days=i) for i in range(span_days)]
        labels = _day_labels(days)
        day_keys = [d.isoformat() for d in days]
        w_buckets = _bucket_by_day(w_batches, day_keys)
        m_buckets = _bucket_by_day(m_batches, day_keys)

    else:
        raise ValueError(f"unknown range {range_!r}")

    w_total, w_success = _totals(w_batches)
    m_total, m_success = _totals(m_batches)

    return {
        "labels": labels,
        "weighing": {
            "success": [b["success"] for b in w_buckets],
            "fail": [b["fail"] for b in w_buckets],
        },
        "mixing": {
            "success": [b["success"] for b in m_buckets],
            "fail": [b["fail"] for b in m_buckets],
        },
        "totals": {
            "batches": w_total + m_total,
            "successful_weighing": w_success,
            "successful_mixing": m_success,
        },
    }


# ------------------------------------------------------------- system metrics

_SYSTEM_METRIC_COLUMNS = (
    "fps_avg", "fps_min", "mem_percent", "mem_used_mb", "swap_percent",
    "station_rss_mb", "cpu_percent", "cpu_temp_c",
)


def record_system_metrics(row: dict, timestamp: datetime) -> None:
    """One per-minute summary from webapp/system_metrics.py."""
    with _lock, closing(_connect()) as conn:
        conn.execute(
            f"INSERT INTO system_metrics (ts, {', '.join(_SYSTEM_METRIC_COLUMNS)}) "
            f"VALUES ({', '.join('?' * (len(_SYSTEM_METRIC_COLUMNS) + 1))})",
            (_local_iso(timestamp), *(row.get(c) for c in _SYSTEM_METRIC_COLUMNS)),
        )
        conn.commit()


def system_metrics_averages(since: datetime) -> dict:
    """Averages of the per-minute rows since `since`. fps_avg ignores
    minutes Station 2 wasn't running; fps_min is the lowest minute."""
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT AVG(fps_avg) AS fps_avg, MIN(fps_min) AS fps_min, AVG(mem_percent) AS mem_percent, "
            "MAX(mem_percent) AS mem_percent_max, AVG(station_rss_mb) AS station_rss_mb, "
            "MAX(station_rss_mb) AS station_rss_mb_max, AVG(cpu_temp_c) AS cpu_temp_c, "
            "MAX(cpu_temp_c) AS cpu_temp_c_max FROM system_metrics WHERE ts >= ?",
            (_local_iso(since),),
        ).fetchone()
    return dict(row)


def prune_system_metrics(older_than: datetime) -> None:
    with _lock, closing(_connect()) as conn:
        conn.execute("DELETE FROM system_metrics WHERE ts < ?", (_local_iso(older_than),))
        conn.commit()
