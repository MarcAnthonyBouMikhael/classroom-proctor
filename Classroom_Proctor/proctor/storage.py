from contextlib import contextmanager
from csv import DictWriter
from datetime import datetime, timezone
from io import StringIO
from uuid import uuid4
import json
import sqlite3

from .core import REASONS

DECISIONS = ("Unreviewed", "Movement visible", "Dismissed", "Unclear")


# Read older session reports and clips from the same review database.
ARCHIVED_REASONS = {
    "down_repeat": "Repeated head dips beyond writing posture",
    "left_below": "Visible left wrist below desk line",
    "right_below": "Visible right wrist below desk line",
    "left_cross": "Repeated left wrist descents below desk line",
    "right_cross": "Repeated right wrist descents below desk line",
}


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "review.sqlite3"
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, kind TEXT, label TEXT, created TEXT, started REAL,
                    ended REAL, config TEXT, summary TEXT, status TEXT DEFAULT 'running'
                );
                CREATE TABLE IF NOT EXISTS flags (
                    id TEXT PRIMARY KEY, session TEXT REFERENCES sessions(id), seat INTEGER, rule TEXT,
                    onset REAL, trigger REAL, detail TEXT, clip_state TEXT DEFAULT 'pending',
                    clip_start REAL, clip_end REAL, partial INTEGER, clip_error TEXT,
                    decision TEXT DEFAULT 'Unreviewed', note TEXT DEFAULT '', reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS flags_time ON flags(session, trigger);
            """)

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def recover(self):
        with self.db() as db:
            db.execute("UPDATE flags SET clip_state='unavailable', clip_error='The application stopped before the replay finished.' WHERE clip_state='pending'")
            db.execute("UPDATE sessions SET status='interrupted' WHERE status='running'")

    def add_session(self, kind, label, started, config):
        sid = uuid4().hex[:14]
        with self.db() as db:
            db.execute("INSERT INTO sessions (id,kind,label,created,started,config) VALUES (?,?,?,?,?,?)",
                       (sid, kind, label, timestamp(), started, json.dumps(config)))
        return sid

    def finish(self, sid, ended, summary, status):
        with self.db() as db:
            db.execute("UPDATE sessions SET ended=?,summary=?,status=? WHERE id=?",
                       (ended, json.dumps(summary), status, sid))

    def add_flag(self, sid, flag):
        event = uuid4().hex
        with self.db() as db:
            db.execute("INSERT INTO flags (id,session,seat,rule,onset,trigger,detail) VALUES (?,?,?,?,?,?,?)",
                       (event, sid, flag.seat, flag.rule, flag.onset, flag.trigger, flag.detail))
        return event

    def replay(self, eid, start=None, end=None, partial=None, error=None):
        with self.db() as db:
            db.execute("UPDATE flags SET clip_start=?,clip_end=?,partial=?,clip_state=?,clip_error=? WHERE id=?",
                       (start, end, partial, "unavailable" if error else "ready", error, eid))

    def clip_path(self, eid):
        return self.folder / "replays" / (eid + ".mp4")

    @staticmethod
    def event_row(row):
        e = dict(row)
        e["reason"] = REASONS.get(e["rule"]) or ARCHIVED_REASONS.get(e["rule"], e["rule"])
        e["partial"] = bool(e["partial"]) if e["partial"] is not None else None
        return e

    def sessions(self):
        with self.db() as db:
            return [dict(row) for row in db.execute(
                "SELECT id,kind,label,created,started,ended,status FROM sessions ORDER BY rowid DESC"
            ).fetchall()]

    def report(self, sid):
        with self.db() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            if row is None:
                return None
            events = db.execute("SELECT * FROM flags WHERE session=? ORDER BY trigger,seat,rule", (sid,)).fetchall()
        session = dict(row)
        for k in ("config", "summary"):
            if session[k] is not None:
                session[k] = json.loads(session[k])
        return {"schema": 2, "session": session, "events": [self.event_row(row) for row in events]}

    def event(self, eid):
        with self.db() as db:
            row = db.execute("SELECT * FROM flags WHERE id=?", (eid,)).fetchone()
        return self.event_row(row) if row else None

    def review(self, eid, decision, note):
        if decision not in DECISIONS:
            raise ValueError("Choose a decision from the list.")
        with self.db() as db:
            result = db.execute("UPDATE flags SET decision=?,note=?,reviewed_at=? WHERE id=?",
                                (decision, note.strip(), timestamp(), eid))
            return result.rowcount == 1


def export_csv(events):
    out = StringIO(newline="")
    fields = ["session", "seat", "rule", "reason", "onset", "trigger", "detail", "clip_state",
              "clip_start", "clip_end", "partial", "decision", "note", "reviewed_at"]
    writer = DictWriter(out, fields)
    writer.writeheader()
    for e in events:
        row = {k: e.get(k, "") for k in fields}
        for k, v in row.items():
            if isinstance(v, str) and (v.startswith(("\t", "\r", "\n")) or v.lstrip().startswith(("=", "+", "-", "@"))):
                row[k] = "'" + v
        writer.writerow(row)
    return "\ufeff" + out.getvalue()
