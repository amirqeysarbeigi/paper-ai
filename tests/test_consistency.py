import json
import sqlite3

import numpy as np
import pytest
from paper_ai import service
from paper_ai.chunking import build_chunks
from paper_ai.index import DEFAULT_MODEL, save_index
from paper_ai.models import Element
from paper_ai.storage import Store


class Encoder:
    revision = "fixture"

    def __init__(self, *args):
        pass

    def encode(self, texts):
        return np.array([[1.0, 0.0]] * len(texts))


@pytest.fixture
def example(tmp_path, monkeypatch):
    store = Store(tmp_path / "db")
    store.initialize()
    source = tmp_path / "fixture.pdf"
    source.write_bytes(b"unit test only")
    monkeypatch.setattr(service, "Embedder", Encoder)
    monkeypatch.setattr(
        service,
        "parse_pdf",
        lambda *a, **kw: ({}, [Element("paragraph", "original", 2)], ""),
    )
    pid, _ = service.ingest(store, source)
    return store, source, pid


def lookup(s, pid, model=DEFAULT_MODEL):
    return service.retrieve(s, pid, "question", limit=1, model=model, device="cpu")[1][
        0
    ]["text"]


def test_failure_preserves_index(example, monkeypatch):
    s, p, pid = example

    def broken(*a):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(service, "save_index", broken)
    with pytest.raises(RuntimeError):
        service.ingest(s, p, force=True)
    assert lookup(s, pid) == "original" and service.ingest(s, p)[1]


def test_db_failure_rolls_back(example):
    s, p, pid = example
    with s.connect() as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT,'fail'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        service.ingest(s, p, force=True)
    assert lookup(s, pid) == "original"


def test_swap_and_remove(example, monkeypatch):
    s, p, pid = example
    old = s.generation(s.find_paper(pid))
    monkeypatch.setattr(
        service,
        "parse_pdf",
        lambda *a, **kw: ({}, [Element("paragraph", "updated", 1)], ""),
    )
    service.ingest(s, p, force=True)
    assert lookup(s, pid) == "updated" and old.exists()
    s.remove(pid)
    assert not old.exists() and not s.list_papers()


def test_model_mismatch(example):
    s, p, pid = example
    with pytest.raises(ValueError):
        lookup(s, pid, "another")
    with pytest.raises(ValueError):
        service.ingest(s, p, model="different")
    meta = json.loads(s.find_paper(pid)["metadata_json"])
    assert meta["embedding"]["dimensions"] == 2


def test_corrupt_index(example):
    s, p, pid = example
    (s.generation(s.find_paper(pid)) / "vector_ids.json").write_text("[]")
    with pytest.raises(ValueError):
        lookup(s, pid)
    with pytest.raises(ValueError):
        service.ingest(s, p)


def test_invalid_ids(tmp_path):
    with pytest.raises(ValueError):
        save_index(tmp_path, ["a", "a"], np.ones((2, 2)))


def test_page_accuracy():
    parts = build_chunks(
        "a", [Element("paragraph", "x" * 2200, 1), Element("paragraph", "end", 2)]
    )
    assert len(parts) == 4 and parts[0].pages == [1] and parts[-1].pages == [2]
    assert max(len(c.text) for c in parts) <= 900


def test_changed_catalog_text(example):
    s, _, pid = example
    with s.connect() as db:
        db.execute("UPDATE chunks SET text='modified'")
    with pytest.raises(ValueError):
        lookup(s, pid)


def test_partial_removal_denied(example):
    from paper_ai.cli import main

    s, _, pid = example
    assert main(["--data-dir", str(s.root), "remove", pid[:-1], "--yes"]) == 2
    assert lookup(s, pid) == "original"
