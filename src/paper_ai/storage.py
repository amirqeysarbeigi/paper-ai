from __future__ import annotations

import fcntl
import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DEFAULT_HOME = Path("~/.local/share/paper-ai").expanduser()


def data_home(value: str | None = None) -> Path:
    return Path(value).expanduser().resolve() if value else DEFAULT_HOME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(title: str, digest: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] or "paper"
    return f"{slug}-{digest[:10]}"


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.papers = root / "papers"
        self.db_path = root / "papers.sqlite3"

    def initialize(self) -> None:
        self.papers.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS papers (
                id TEXT PRIMARY KEY, sha256 TEXT UNIQUE NOT NULL, title TEXT NOT NULL,
                source_path TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                metadata_json TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, text TEXT NOT NULL,
                metadata_json TEXT NOT NULL, FOREIGN KEY(paper_id) REFERENCES papers(id))""")
            db.execute("CREATE INDEX IF NOT EXISTS chunks_paper_id ON chunks(paper_id)")

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        return db

    def find_digest(self, digest: str) -> sqlite3.Row | None:
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM papers WHERE sha256 = ?", (digest,)
            ).fetchone()

    def find_paper(self, term: str) -> sqlite3.Row:
        with self.connect() as db:
            exact = db.execute("SELECT * FROM papers WHERE id = ?", (term,)).fetchone()
            rows = (
                [exact]
                if exact
                else db.execute(
                    "SELECT * FROM papers WHERE instr(lower(id),?) OR instr(lower(title),?)",
                    (term.lower(),) * 2,
                ).fetchall()
            )
        if not rows:
            raise ValueError(f"No paper matches {term!r}. Run 'paper-ai list'.")
        if len(rows) > 1:
            raise ValueError(
                "Paper name is ambiguous; use an id: "
                + ", ".join(r["id"] for r in rows)
            )
        return rows[0]

    def chunks(self, paper_id: str) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM chunks WHERE paper_id = ? ORDER BY id", (paper_id,)
            ).fetchall()

    def list_papers(self) -> list[sqlite3.Row]:
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM papers ORDER BY created_at DESC"
            ).fetchall()

    def paper_dir(self, paper_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]+", paper_id):
            raise ValueError("Invalid ID")
        return self.papers / paper_id

    @contextmanager
    def lock(self, exclusive=True):
        # Readers keep the referenced generation alive through the entire lookup.
        with (self.root / ".lock").open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def commit(self, paper_id, digest, title, overview, records):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
            db.execute(
                """INSERT INTO papers(id,sha256,title,source_path,metadata_json)
                        VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                        title=excluded.title,metadata_json=excluded.metadata_json,
                        source_path=excluded.source_path WHERE papers.sha256=excluded.sha256""",
                (paper_id, digest, title, "source.pdf", json.dumps(overview)),
            )
            if db.execute("SELECT changes()").fetchone()[0] != 1:
                raise ValueError("ID collision")
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?)",
                [(c.id, paper_id, c.text, json.dumps(c.metadata())) for c in records],
            )

    def generation(self, row):
        name = json.loads(row["metadata_json"]).get("generation", "")
        if name and not re.fullmatch(r"v-[a-f0-9]{32}", name):
            raise ValueError("Invalid generation")
        return self.paper_dir(row["id"]) / name

    def remove(self, paper_id):
        with self.lock():
            row = self.find_paper(paper_id)
            if row["id"] != paper_id:
                raise ValueError("Use the full paper ID")
            directory = self.paper_dir(paper_id)
            with self.connect() as db:
                db.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
                db.execute("DELETE FROM papers WHERE id=?", (paper_id,))
            if directory.exists():
                shutil.rmtree(directory)
