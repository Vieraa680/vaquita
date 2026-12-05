from collections.abc import Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import uuid

from vaquita.core.text_prep import tokenize
from vaquita.memory.base import BaseMemory, MemoryRecord

DEFAULT_MEMORY_DB_PATH = Path.home() / ".config" / "vaquita" / "memory.db"


class EpisodicMemoryStore(BaseMemory):
    """SQLite-backed episodic memory store with FTS5 indexing, tag matching, and recency weighting."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_MEMORY_DB_PATH
        self._fts_enabled = False
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_episodes_category ON episodes(category)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_episodes_created_at ON episodes(created_at)"
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                        episode_id UNINDEXED,
                        content,
                        tags,
                        tokenize = 'unicode61 remove_diacritics 2'
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO episodes_fts (episode_id, content, tags)
                    SELECT e.id, e.content, e.tags
                    FROM episodes e
                    WHERE NOT EXISTS (
                        SELECT 1 FROM episodes_fts f WHERE f.episode_id = e.id
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()

    def store(
        self,
        content: str,
        category: str = "general",
        tags: Sequence[str] | None = None,
    ) -> str:
        record_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        clean_content = content.strip()
        clean_category = category.strip().lower()
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        tags_json = json.dumps(clean_tags)
        tags_text = " ".join(clean_tags)

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO episodes (id, content, category, tags, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (record_id, clean_content, clean_category, tags_json, now),
            )
            if self._fts_enabled:
                conn.execute(
                    """
                    INSERT INTO episodes_fts (episode_id, content, tags)
                    VALUES (?, ?, ?)
                    """,
                    (record_id, clean_content, tags_text),
                )
            conn.commit()

        return record_id

    def delete(self, record_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM episodes WHERE id = ?",
                (record_id,),
            )
            if self._fts_enabled:
                conn.execute(
                    "DELETE FROM episodes_fts WHERE episode_id = ?",
                    (record_id,),
                )
            conn.commit()
            return cursor.rowcount > 0

    @staticmethod
    def _recency_factor(created_at: str, now_utc: datetime) -> float:
        try:
            ts = datetime.fromisoformat(created_at)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now_utc - ts).total_seconds() / 86400.0)
        except ValueError:
            return 0.85
        return 0.85 + 0.15 * math.exp(-age_days / 30.0)

    def _fetch_candidates(
        self,
        query_tokens: list[str],
        category: str | None,
    ) -> list[tuple[sqlite3.Row, float | None]]:
        with self._get_connection() as conn:
            if self._fts_enabled:
                fts_query = " OR ".join(f'"{tok}"' for tok in query_tokens)
                params: list[str] = [fts_query]
                sql = (
                    "SELECT e.id, e.content, e.category, e.tags, e.created_at, "
                    "bm25(episodes_fts) AS rank "
                    "FROM episodes_fts "
                    "JOIN episodes e ON e.id = episodes_fts.episode_id "
                    "WHERE episodes_fts MATCH ?"
                )
                if category:
                    sql += " AND e.category = ?"
                    params.append(category.strip().lower())
                rows = conn.execute(sql, params).fetchall()
                return [(row, float(row["rank"])) for row in rows]

            where_clauses: list[str] = []
            like_params: list[str] = []
            if category:
                where_clauses.append("category = ?")
                like_params.append(category.strip().lower())

            like_conditions = ["(content LIKE ? OR tags LIKE ?)" for _ in query_tokens]
            where_clauses.append(f"({' OR '.join(like_conditions)})")
            for token in query_tokens:
                pattern = f"%{token}%"
                like_params.extend([pattern, pattern])

            sql = "SELECT id, content, category, tags, created_at FROM episodes"
            if where_clauses:
                sql += " WHERE " + " AND ".join(where_clauses)
            rows = conn.execute(sql, like_params).fetchall()
            return [(row, None) for row in rows]

    def search(
        self,
        query: str,
        limit: int = 5,
        category: str | None = None,
    ) -> list[MemoryRecord]:
        query_tokens = sorted(set(tokenize(query)))
        if not query_tokens:
            return []

        candidates = self._fetch_candidates(query_tokens, category)
        now_utc = datetime.now(timezone.utc)
        scored_records: list[MemoryRecord] = []

        for row, bm25_rank in candidates:
            content = str(row["content"])
            tags_list = json.loads(row["tags"]) if row["tags"] else []
            tags_str = " ".join(str(t) for t in tags_list)
            doc_tokens = set(tokenize(content)) | set(tokenize(tags_str))
            if not doc_tokens:
                continue

            matched = sum(1 for token in query_tokens if token in doc_tokens)
            if matched == 0:
                continue

            overlap_score = matched / math.sqrt(len(query_tokens) * len(doc_tokens))
            bm25_bonus = 0.0
            if bm25_rank is not None and bm25_rank < 0.0:
                positive_bm25 = -bm25_rank
                bm25_bonus = 0.15 * (positive_bm25 / (1.0 + positive_bm25))

            recency = self._recency_factor(str(row["created_at"]), now_utc)
            final_score = min(1.0, (overlap_score + bm25_bonus) * recency)

            record = MemoryRecord(
                id=str(row["id"]),
                content=content,
                category=str(row["category"]),
                timestamp=str(row["created_at"]),
                tags=tuple(str(t) for t in tags_list),
                score=round(final_score, 4),
            )
            scored_records.append(record)

        scored_records.sort(key=lambda rec: (rec.score, rec.timestamp), reverse=True)
        return scored_records[: max(1, limit)]
