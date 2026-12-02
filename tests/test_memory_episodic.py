from pathlib import Path

from vaquita.memory import BaseMemory, EpisodicMemoryStore


def test_episodic_memory_store_implements_protocol(tmp_path: Path) -> None:
    store = EpisodicMemoryStore(db_path=tmp_path / "memory.db")
    assert isinstance(store, BaseMemory)


def test_episodic_memory_store_lifecycle_and_relevance_search(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    store = EpisodicMemoryStore(db_path=db_file)

    id_1 = store.store(
        content="Configuramos el servidor nginx en el puerto 8080",
        category="system",
        tags=["nginx", "web"],
    )
    id_2 = store.store(
        content="Entrenamos el mini transformer con atencion causal y embeddings",
        category="neural",
        tags=["transformer", "ia"],
    )
    id_3 = store.store(
        content="Compramos cafe de grano para la oficina",
        category="personal",
        tags=["compras"],
    )

    assert id_1 and id_2 and id_3

    # Query matching nginx episode
    nginx_results = store.search("nginx servidor", limit=2)
    assert len(nginx_results) > 0
    assert nginx_results[0].id == id_1
    assert nginx_results[0].score > 0.0
    assert "nginx" in nginx_results[0].tags

    # Category filtered search
    neural_results = store.search("transformer", category="neural")
    assert len(neural_results) == 1
    assert neural_results[0].id == id_2

    # Query with no match
    empty_results = store.search("astronauta luna marte")
    assert empty_results == []

    # Deletion
    assert store.delete(id_3) is True
    assert store.delete("non_existent_id") is False
    assert len(store.search("cafe")) == 0


def test_episodic_memory_matches_tags_and_prefers_recent_entries(tmp_path: Path) -> None:
    import sqlite3
    from datetime import datetime, timedelta, timezone

    db_file = tmp_path / "memory.db"
    store = EpisodicMemoryStore(db_path=db_file)

    tag_only_id = store.store(
        content="Deploy listo en produccion",
        category="work",
        tags=["kubernetes", "helm"],
    )
    tag_results = store.search("kubernetes")
    assert [r.id for r in tag_results] == [tag_only_id]

    older_id = store.store(content="Backup mensual postgres", category="system")
    newer_id = store.store(content="Backup mensual postgres", category="system")

    old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
    with sqlite3.connect(db_file) as conn:
        conn.execute("UPDATE episodes SET created_at = ? WHERE id = ?", (old_ts, older_id))
        conn.commit()

    ranked = store.search("backup postgres", limit=2)
    assert [r.id for r in ranked] == [newer_id, older_id]
    assert ranked[0].score > ranked[1].score


def test_episodic_memory_backfills_legacy_database_into_fts5(tmp_path: Path) -> None:
    import sqlite3

    db_file = tmp_path / "legacy.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE episodes (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                tags TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO episodes (id, content, category, tags, created_at)
            VALUES ('legacy1', 'Migracion de servidor antiguo', 'infra', '["docker", "arch"]', '2026-01-01T00:00:00+00:00')
            """
        )
        conn.commit()

    store = EpisodicMemoryStore(db_path=db_file)
    by_content = store.search("migracion servidor")
    assert [r.id for r in by_content] == ["legacy1"]

    by_tag = store.search("docker")
    assert [r.id for r in by_tag] == ["legacy1"]

    assert store.delete("legacy1") is True
    assert store.search("migracion") == []
