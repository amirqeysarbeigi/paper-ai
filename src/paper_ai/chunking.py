from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable

from .models import Chunk, Element


def _sentences(text: str, limit: int = 1800) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and len(current) + len(sentence) + 1 > limit:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return [p[i : i + limit] for p in parts for i in range(0, len(p), limit)]


def build_chunks(paper_id: str, elements: Iterable[Element]) -> list[Chunk]:
    """Create section-aware chunks; assets remain standalone and are attached to nearby text."""
    path: list[str] = []
    buckets: dict[tuple[str, ...], list[Element]] = defaultdict(list)
    assets: dict[tuple[str, ...], list[Element]] = defaultdict(list)
    for element in elements:
        if element.kind == "heading":
            level = 1
            match = re.match(r"^(\d+(?:\.\d+)*)\s+", element.text)
            if match:
                level = match.group(1).count(".") + 1
            path = path[: level - 1] + [element.text.strip()]
        elif element.kind in {"table", "figure", "equation"}:
            assets[tuple(path)].append(element)
        elif element.text.strip():
            buckets[tuple(path)].append(element)
    output: list[Chunk] = []
    ordinal = 0
    for section, paras in buckets.items():
        for p in paras:
            related = [x for x in assets[section] if x.page == p.page]
            for part in _sentences(p.text.strip(), limit=900):
                ordinal += 1
                output.append(
                    Chunk(
                        id=f"{paper_id}:text:{ordinal:04d}",
                        paper_id=paper_id,
                        kind="section",
                        text=part,
                        section_path=list(section),
                        pages=[] if p.page is None else [p.page],
                        source_refs=[p.source_ref] if p.source_ref else [],
                        assets=[
                            {
                                "kind": a.kind,
                                "label": a.label,
                                "page": a.page,
                                "path": a.asset_path,
                            }
                            for a in related
                        ],
                    )
                )
    for section, items in assets.items():
        for asset in items:
            ordinal += 1
            output.append(
                Chunk(
                    id=f"{paper_id}:{asset.kind}:{ordinal:04d}",
                    paper_id=paper_id,
                    kind=asset.kind,
                    text=f"{asset.label or asset.kind.title()}: {asset.text}".strip(),
                    section_path=list(section),
                    pages=[asset.page] if asset.page else [],
                    source_refs=[asset.source_ref] if asset.source_ref else [],
                    assets=[
                        {
                            "kind": asset.kind,
                            "label": asset.label,
                            "page": asset.page,
                            "path": asset.asset_path,
                        }
                    ],
                )
            )
    if not output:
        raise ValueError("Parser produced no retrievable content.")
    return output
