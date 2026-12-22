# Paper AI

Find evidence in a local research PDF and return ranked passages, page references and associated assets as Markdown or JSON. The command-line tool retrieves text. The `chat` alias prints the same evidence in Markdown and does not generate an answer.

## How retrieval works

Docling extracts text, headings, figures and tables from born-digital documents. Each paragraph retains its own page and source reference. The chunker splits long paragraphs into spans of at most 900 characters and links same-page assets in the current section. MiniLM produces normalized embeddings. NumPy computes exact dot-product rankings for one document at a time. SQLite stores the catalog and the matching text.

## Run locally

Tested with Python 3.11. Create a fresh environment from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install .
python -m pytest -q
python -m pip install -r requirements-demo.txt
python demo.py
paper-ai --data-dir artifacts/index add --no-compile artifacts/command-guide.pdf
paper-ai --data-dir artifacts/index list
paper-ai --data-dir artifacts/index query command-guide "How can I delete a paper?" --top-k 3 --format json
```

Use macOS or Linux. The first ingestion requires network access or cached Docling and MiniLM weights. The default device is CPU. Set `--device mps` before the command for compatible Apple hardware. To use another model, supply the same `--model organization/model@commit` with an immutable 40-character commit at ingestion and query time.

## Retrieval smoke check

The included guide has one short topic per page. Using the default model on CPU, the expected page ranked first for each question.

| Query | Expected page | First result | Similarity |
|---|---:|---:|---:|
| How do I index a PDF locally? | 1 | 1 | 0.931 |
| How can I delete a paper? | 2 | 2 | 0.787 |
| How do I retrieve page citations? | 3 | 3 | 0.783 |

Recall@1 and mean reciprocal rank were both 1.0 on these three checks. They test wiring and citations. They cannot establish retrieval quality on research papers.

## Storage and failure handling

- The default data directory is `~/.local/share/paper-ai`. It contains PDF copies, extracted text, images, metadata and embeddings. Treat this directory as private.
- Duplicate ingestion checks the PDF digest, embedding model and stored artifacts. A forced rebuild writes a separate generation before switching the catalog and chunks in one SQLite transaction. A failed rebuild leaves the previous generation usable.
- Readers share a file lock. Writers wait for readers and serialize ingestion. Queries check model revision, dimensions, vector and ID checksums and catalog contents. Older indexes without these checks need a rebuild using the original PDF and `add --force`.
- Successful rebuilds keep prior generations, which consume disk space. To delete all generations of a paper, use `remove` with its full ID and `--yes`. Back up the store before deletion.

## Limits and terms

OCR is off. Scanned pages, unusual reading order, long tables and the encoder's token limit can reduce coverage. The parser warns if it cannot render assets. Query verification reads files from disk, so large single-document stores may be slow. The storage protocol assumes a local filesystem and cooperative clients.

The package declares MIT. [Docling](https://github.com/docling-project/docling) is MIT and its [model artifacts](https://huggingface.co/docling-project/docling-models) have separate terms. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is Apache 2.0. No third-party PDFs, weights or indexes are included.
