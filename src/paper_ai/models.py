from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Element:
    kind: str
    text: str
    page: int | None = None
    label: str | None = None
    asset_path: str | None = None
    source_ref: str | None = None


@dataclass
class Chunk:
    id: str
    paper_id: str
    kind: str
    text: str
    section_path: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    parent_id: str | None = None
    assets: list[dict[str, Any]] = field(default_factory=list)
    source_refs: list[str] = field(default_factory=list)

    def metadata(self) -> dict[str, Any]:
        return {
            k: v for k, v in asdict(self).items() if k not in {"text", "paper_id", "id"}
        }
