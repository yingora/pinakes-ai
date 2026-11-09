from concurrent.futures import ThreadPoolExecutor
import sqlite3
from uuid import uuid4

import pytest
from pinakes.interaction_log import InteractionStore, configured_store


def test_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("PINAKES_INTERACTION_DB", raising=False)
    assert configured_store() is None
    assert not list(tmp_path.iterdir())


def test_concurrent_records_and_explicit_feedback(tmp_path):
    store = InteractionStore(tmp_path / "events.sqlite3")
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: store.record(evidence_count=3, citation_count=2), range(12)))
    assert len(set(ids)) == 12
    store.feedback(ids[0], False)
    store.feedback(ids[0], True)
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("SELECT count(*) FROM interactions").fetchone()[0] == 12
        assert connection.execute("SELECT useful FROM feedback ORDER BY id").fetchall() == [(0,), (1,)]
        columns = {row[1] for row in connection.execute("PRAGMA table_info(interactions)")}
        assert columns == {"id", "created_at", "evidence_count", "citation_count"}
    with pytest.raises(sqlite3.IntegrityError):
        store.feedback(str(uuid4()), True)
    with pytest.raises(ValueError):
        store.feedback(ids[0], "yes")
    with pytest.raises(ValueError):
        store.record(evidence_count=-1, citation_count=0)
