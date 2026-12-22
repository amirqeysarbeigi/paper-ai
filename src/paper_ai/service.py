from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from .chunking import build_chunks
from .index import DEFAULT_MODEL, Embedder, save_index, search_index
from .parser import parse_pdf
from .storage import Store, sha256_file, stable_id


def _overview(
    raw: dict[str, Any], title: str, paper_id: str, digest: str, chunks: list[Any]
) -> dict[str, Any]:
    text_items = raw.get("texts", [])
    abstract = next(
        (
            x.get("text", "")
            for x in text_items
            if "abstract" in x.get("text", "").lower()[:20]
        ),
        "",
    )
    headings = [
        x.get("text", "")
        for x in text_items
        if "section_header" in str(x.get("label", ""))
    ]
    metadata = raw.get("metadata") or raw.get("meta") or {}
    return {
        "id": paper_id,
        "title": title,
        "authors": metadata.get("authors", []) if isinstance(metadata, dict) else [],
        "source_metadata": metadata,
        "sha256": digest,
        "abstract": abstract,
        "outline": headings,
        "key_assets": {
            "tables": len(raw.get("tables", [])),
            "figures": len(raw.get("pictures", [])),
            "equations": sum(
                "equation" in str(x.get("label", "")).lower() for x in text_items
            ),
        },
        "chunks": len(chunks),
        "parser": "Docling",
    }


def catalog_hash(items):
    content = json.dumps(sorted(items), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


def checksums(directory):
    return {
        name: sha256_file(directory / name)
        for name in ("source.pdf", "vectors.npy", "vector_ids.json")
    }


def validate(store, row, model):
    meta = json.loads(row["metadata_json"])
    if not meta.get("generation"):
        raise ValueError("Legacy index. Rebuild with --force.")
    folder = store.generation(row)
    if meta["embedding"]["model"] != model:
        raise ValueError("Model mismatch. Use the indexed model or --force.")
    if checksums(folder) != meta["checksums"]:
        raise ValueError("Index checksum mismatch. Rebuild with --force.")
    ids = json.loads((folder / "vector_ids.json").read_text())
    records = {r["id"]: r for r in store.chunks(row["id"])}
    if (
        len(records) != len(ids)
        or set(records) != set(ids)
        or len(ids) != meta["chunks"]
        or meta.get("catalog_hash")
        != catalog_hash(
            (k, r["text"], json.loads(r["metadata_json"])) for k, r in records.items()
        )
    ):
        raise ValueError("Index disagrees with the catalog")
    return folder, records, meta["embedding"]


def ingest(
    store: Store,
    source: Path,
    *,
    force=False,
    model=DEFAULT_MODEL,
    device="cpu",
    compile_models=True,
):
    if not source.is_file():
        raise ValueError("PDF file does not exist.")
    if source.suffix.lower() != ".pdf":
        raise ValueError("Only .pdf files are supported.")
    with store.lock():
        digest = sha256_file(source)
        existing = store.find_digest(digest)
        if existing and not force:
            validate(store, existing, model)
            return existing["id"], True
        paper_id = existing["id"] if existing else stable_id(source.stem, digest)
        version = "v-" + uuid.uuid4().hex
        dest = store.paper_dir(paper_id) / version
        dest.mkdir(parents=True)
        try:
            shutil.copyfile(source, dest / "source.pdf")
            if sha256_file(dest / "source.pdf") != digest:
                raise ValueError("Input changed during ingestion")
            raw, elements, markdown = parse_pdf(
                dest / "source.pdf", dest, device=device, compile_models=compile_models
            )
            title = next(
                (s[2:].strip() for s in markdown.splitlines() if s.startswith("# ")),
                source.stem,
            )
            chunks = build_chunks(paper_id, elements)
            encoder = Embedder(model, device)
            vectors = encoder.encode([c.text for c in chunks])
            save_index(dest, [c.id for c in chunks], vectors)
            overview = _overview(raw, title, paper_id, digest, chunks)
            overview.update(
                generation=version,
                catalog_hash=catalog_hash((c.id, c.text, c.metadata()) for c in chunks),
                checksums=checksums(dest),
                embedding={
                    "model": model,
                    "revision": encoder.revision,
                    "device": device,
                    "normalized": True,
                    "dimensions": vectors.shape[1],
                },
            )
            (dest / "overview.json").write_text(
                json.dumps(overview, indent=2, ensure_ascii=False)
            )
            (dest / "overview.md").write_text(
                "# "
                + title
                + "\n\n"
                + (overview["abstract"] or "No abstract detected.")
                + "\n\n## Outline\n"
                + "\n".join("- " + x for x in overview["outline"])
            )
            store.commit(paper_id, digest, title, overview, chunks)
        except Exception:
            # Never discard a generation that SQLite already made active.
            current = store.find_digest(digest)
            if current is None or store.generation(current) != dest:
                shutil.rmtree(dest, ignore_errors=True)
            raise
        # Older generations remain as local recovery copies until explicit removal.
        return paper_id, False


def retrieve(
    store: Store, paper: str, question: str, *, limit: int, model: str, device: str
):
    if limit < 1 or not question.strip():
        raise ValueError("Provide a question and positive top-k")
    with store.lock(False):
        row = store.find_paper(paper)
        folder, records, info = validate(store, row, model)
        encoder = Embedder(model, device)
        if encoder.revision != info["revision"]:
            raise ValueError("Model revision mismatch")
        vector = encoder.encode([question])[0]
        if vector.size != info["dimensions"]:
            raise ValueError("Dimension mismatch")
        hits = search_index(folder, vector, limit)
        return row, [
            {
                "id": k,
                "score": s,
                "text": records[k]["text"],
                "metadata": json.loads(records[k]["metadata_json"]),
            }
            for k, s in hits
        ]


def evidence_markdown(row: Any, question: str, hits: list[dict[str, Any]]) -> str:
    lines = [
        f"# Evidence bundle: {row['title']}",
        f"Question: {question}",
        "",
        "Use only the cited evidence below; note uncertainty where it is incomplete.",
    ]
    for hit in hits:
        m = hit["metadata"]
        loc = "; ".join(
            filter(
                None,
                [
                    " > ".join(m.get("section_path", [])),
                    "pages " + ", ".join(map(str, m.get("pages", [])))
                    if m.get("pages")
                    else "",
                ],
            )
        )
        lines += [
            "",
            f"## [{hit['id']}] ({loc or 'location unavailable'}, score {hit['score']:.3f})",
            hit["text"],
        ]
        for asset in m.get("assets", []):
            location = asset.get("path") or "structured JSON"
            lines.append(
                f"Asset: {asset.get('kind')} - {asset.get('label') or ''} "
                f"(page {asset.get('page') or '?'}, {location})"
            )
    return "\n".join(lines) + "\n"
