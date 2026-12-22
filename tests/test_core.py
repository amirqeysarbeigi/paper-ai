from __future__ import annotations

from pathlib import Path

import numpy as np
from paper_ai.chunking import build_chunks
from paper_ai.cli import main
from paper_ai.index import save_index, search_index
from paper_ai.models import Element
from paper_ai.service import evidence_markdown
from paper_ai.storage import Store, sha256_file, stable_id


def test_hash_and_id_are_stable(tmp_path: Path) -> None:
    file = tmp_path / "p.pdf"
    file.write_bytes(b"same")
    digest = sha256_file(file)
    assert digest == sha256_file(file)
    assert stable_id("A Paper: Test!", digest) == stable_id("A Paper: Test!", digest)


def test_section_chunks_keep_context_and_assets() -> None:
    chunks = build_chunks(
        "p-1",
        [
            Element("heading", "1 Introduction", 1),
            Element("paragraph", "Useful evidence.", 1),
            Element("figure", "Figure 1 shows results.", 1, "Figure 1", "assets/f.png"),
        ],
    )
    section = next(c for c in chunks if c.kind == "section")
    assert section.section_path == ["1 Introduction"]
    assert section.pages == [1]
    assert section.assets[0]["path"] == "assets/f.png"


def test_persistent_index(tmp_path: Path) -> None:
    save_index(tmp_path, ["a", "b"], np.array([[1, 0], [0, 1]], dtype=np.float32))
    assert (
        search_index(tmp_path, np.array([0.9, 0.1], dtype=np.float32), 1)[0][0] == "a"
    )


def test_store_and_cli_errors(tmp_path: Path, capsys) -> None:
    store = Store(tmp_path)
    store.initialize()
    assert (
        main(["--data-dir", str(tmp_path), "add", str(tmp_path / "missing.pdf")]) == 2
    )
    assert "does not exist" in capsys.readouterr().err
    assert main(["--data-dir", str(tmp_path), "remove", "nothing"]) == 2


def test_store_detects_duplicate_hash(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.initialize()
    store.commit("paper-abc", "a" * 64, "Paper", {}, [])
    assert store.find_digest("a" * 64)["id"] == "paper-abc"


def test_evidence_format_contains_citations() -> None:
    row = {"title": "Paper"}
    output = evidence_markdown(
        row,
        "What?",
        [
            {
                "id": "p:text:1",
                "score": 0.9,
                "text": "Answer evidence",
                "metadata": {"section_path": ["Methods"], "pages": [3], "assets": []},
            }
        ],
    )
    assert "pages 3" in output and "[p:text:1]" in output
