from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class Database:
    """Stores session metadata only. Images stay on disk; we keep their paths."""

    def __init__(self, path):
        self.path = Path(path) if str(path) != ":memory:" else path
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("""CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, mode TEXT,
            model_a TEXT, model_b TEXT, source TEXT, n_items INTEGER,
            settings TEXT, performance TEXT, summary TEXT, output_dir TEXT)""")
        self._conn.commit()

    def add_session(self, mode: str, model_a: str, model_b: str, source: str, n_items: int,
                    settings: Dict[str, Any], performance: Dict[str, Any], summary: Dict[str, Any],
                    output_dir: str = "") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sessions(created,mode,model_a,model_b,source,n_items,settings,performance,summary,output_dir)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), mode, model_a, model_b, source, n_items,
                 json.dumps(settings, default=str), json.dumps(performance, default=str),
                 json.dumps(summary, default=str), output_dir))
            self._conn.commit()
            return int(cur.lastrowid)

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def get_session(self, sid: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        return dict(r) if r else None

    def delete_session(self, sid: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE id=?", (sid,))
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions")
            self._conn.commit()

    def export_session_json(self, sid: int, dest: str) -> None:
        s = self.get_session(sid)
        if s is None:
            raise KeyError(sid)
        for k in ("settings", "performance", "summary"):
            try:
                s[k] = json.loads(s[k])
            except (TypeError, ValueError):
                pass
        Path(dest).write_text(json.dumps(s, indent=2), encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
