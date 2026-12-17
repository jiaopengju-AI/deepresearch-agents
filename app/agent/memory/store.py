"""
记忆存储。

默认 SQLite：零依赖、可查看、可评测。接口是 Protocol，未来可以换
Redis/Postgres/向量库，Agent 层不需要改。

设计要点：
- `normalized` 用于去重/冲突检测；
- `superseded_by` 保留历史，不物理删除（可审计）；
- `ttl_days` 支持过期；
- `use_count/last_used_at` 用于排序和淘汰。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from app.agent.memory.schemas import MemoryItem, MemoryType
from app.config import get_settings


class MemoryStore(Protocol):
    def add(self, item: MemoryItem) -> None: ...
    def get(self, memory_id: str) -> MemoryItem | None: ...
    def list(self, user_id: str, include_superseded: bool = False) -> list[MemoryItem]: ...
    def update(self, item: MemoryItem) -> None: ...
    def delete(self, memory_id: str) -> None: ...
    def mark_used(self, memory_ids: list[str]) -> None: ...
    def supersede(self, old_id: str, new_id: str) -> None: ...
    def find_by_normalized(self, user_id: str, normalized: str) -> MemoryItem | None: ...
    def close(self) -> None: ...


def _row_to_item(row: sqlite3.Row) -> MemoryItem:
    data = dict(row)
    data["metadata"] = json.loads(data.get("metadata") or "{}")
    data["type"] = MemoryType(data["type"])
    return MemoryItem(**data)


class SQLiteMemoryStore:
    def __init__(self, db_path: str | Path | None = None):
        settings = get_settings()
        self.db_path = Path(db_path or settings.memory_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=10,
        )
        self._conn.row_factory = sqlite3.Row
        self._setup()
        if settings.vector_backend == "qdrant":
            self._enable_outbox()

    def _enable_outbox(self):
        # Triggers participate in the source transaction, including deletes
        # performed by an older worker. Usage counters never cause re-encoding.
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS vector_outbox (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
                memory_id TEXT NOT NULL, UNIQUE(user_id,memory_id)
            );
            CREATE TABLE IF NOT EXISTS vector_state (key TEXT PRIMARY KEY,value TEXT);
            CREATE TRIGGER IF NOT EXISTS mem_vector_insert AFTER INSERT ON memories
            BEGIN
                INSERT OR REPLACE INTO vector_outbox(user_id,memory_id) VALUES(NEW.user_id,NEW.id);
            END;
            CREATE TRIGGER IF NOT EXISTS mem_vector_change
            AFTER UPDATE OF content,superseded_by,ttl_days,type ON memories
            BEGIN
                INSERT OR REPLACE INTO vector_outbox(user_id,memory_id) VALUES(NEW.user_id,NEW.id);
            END;
            CREATE TRIGGER IF NOT EXISTS mem_vector_delete AFTER DELETE ON memories
            BEGIN
                INSERT OR REPLACE INTO vector_outbox(user_id,memory_id) VALUES(OLD.user_id,OLD.id);
            END;
        """)

    def pending_vectors(self, revision, limit, rebuild=False):
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            active = self._conn.execute("SELECT value FROM vector_state WHERE key='model'").fetchone()
            if rebuild or not active or active[0] != revision:
                self._conn.execute("INSERT OR REPLACE INTO vector_outbox(user_id,memory_id) SELECT user_id,id FROM memories")
                self._conn.execute("INSERT OR REPLACE INTO vector_state VALUES('model',?)", (revision,))
            return self._conn.execute("SELECT * FROM vector_outbox ORDER BY seq LIMIT ?",(limit,)).fetchall()

    def acknowledge_vectors(self, rows):
        # A concurrent edit has a fresh sequence number and remains pending.
        with self._conn:
            self._conn.executemany("DELETE FROM vector_outbox WHERE seq=?", [(r["seq"],) for r in rows])

    def preferences(self, user_id):
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE user_id=? AND type='profile' AND superseded_by IS NULL "
            "AND normalized LIKE 'preference:%'",(user_id,))
        return [_row_to_item(row) for row in rows]


    def _setup(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                type TEXT NOT NULL,
                content TEXT NOT NULL,
                normalized TEXT NOT NULL,
                source TEXT DEFAULT '',
                thread_id TEXT DEFAULT '',
                confidence REAL DEFAULT 0.6,
                importance REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_used_at TEXT,
                use_count INTEGER DEFAULT 0,
                ttl_days INTEGER,
                superseded_by TEXT,
                metadata TEXT DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id);
            CREATE INDEX IF NOT EXISTS idx_mem_user_type ON memories(user_id, type);
            CREATE INDEX IF NOT EXISTS idx_mem_normalized ON memories(user_id, normalized);
            """
        )
        self._conn.commit()

    def add(self, item: MemoryItem) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO memories (
                id, user_id, type, content, normalized, source, thread_id,
                confidence, importance, created_at, updated_at, last_used_at,
                use_count, ttl_days, superseded_by, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.id,
                item.user_id,
                item.type.value,
                item.content,
                item.normalized,
                item.source,
                item.thread_id,
                item.confidence,
                item.importance,
                item.created_at,
                item.updated_at,
                item.last_used_at,
                item.use_count,
                item.ttl_days,
                item.superseded_by,
                json.dumps(item.metadata, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def get(self, memory_id: str) -> MemoryItem | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return _row_to_item(row) if row else None

    def list(self, user_id: str, include_superseded: bool = False) -> list[MemoryItem]:
        sql = "SELECT * FROM memories WHERE user_id = ?"
        params: list = [user_id]
        if not include_superseded:
            sql += " AND superseded_by IS NULL"
        sql += " ORDER BY updated_at DESC"
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_item(row) for row in rows]

    def update(self, item: MemoryItem) -> None:
        item.updated_at = datetime.now(timezone.utc).isoformat()
        self.add(item)

    def delete(self, memory_id: str) -> None:
        self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()

    def mark_used(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        now = datetime.now(timezone.utc).isoformat()
        self._conn.executemany(
            "UPDATE memories SET last_used_at = ?, use_count = use_count + 1 WHERE id = ?",
            [(now, memory_id) for memory_id in memory_ids],
        )
        self._conn.commit()

    def supersede(self, old_id: str, new_id: str) -> None:
        self._conn.execute(
            "UPDATE memories SET superseded_by = ?, updated_at = ? WHERE id = ?",
            (new_id, datetime.now(timezone.utc).isoformat(), old_id),
        )
        self._conn.commit()

    def find_by_normalized(self, user_id: str, normalized: str) -> MemoryItem | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE user_id = ? AND normalized = ? AND superseded_by IS NULL "
            "ORDER BY updated_at DESC LIMIT 1",
            (user_id, normalized),
        ).fetchone()
        return _row_to_item(row) if row else None

    def close(self) -> None:
        self._conn.close()


class InMemoryMemoryStore:
    """测试用。"""

    def __init__(self) -> None:
        self.items: dict[str, MemoryItem] = {}

    def add(self, item: MemoryItem) -> None:
        self.items[item.id] = item

    def get(self, memory_id: str) -> MemoryItem | None:
        return self.items.get(memory_id)

    def list(self, user_id: str, include_superseded: bool = False) -> list[MemoryItem]:
        return [
            item
            for item in self.items.values()
            if item.user_id == user_id and (include_superseded or not item.superseded_by)
        ]

    def update(self, item: MemoryItem) -> None:
        item.updated_at = datetime.now(timezone.utc).isoformat()
        self.items[item.id] = item

    def delete(self, memory_id: str) -> None:
        self.items.pop(memory_id, None)

    def mark_used(self, memory_ids: list[str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        for memory_id in memory_ids:
            if memory_id in self.items:
                self.items[memory_id].last_used_at = now
                self.items[memory_id].use_count += 1

    def supersede(self, old_id: str, new_id: str) -> None:
        if old_id in self.items:
            self.items[old_id].superseded_by = new_id

    def find_by_normalized(self, user_id: str, normalized: str) -> MemoryItem | None:
        for item in self.items.values():
            if (
                item.user_id == user_id
                and item.normalized == normalized
                and not item.superseded_by
            ):
                return item
        return None

    def close(self) -> None:
        return None


def new_memory_id() -> str:
    return f"mem_{uuid.uuid4().hex[:12]}"
