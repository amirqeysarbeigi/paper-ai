from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from .models import Element


def _page(item: dict[str, Any]) -> int | None:
    prov = item.get("prov") or item.get("provenance") or []
    if isinstance(prov, list) and prov:
        value = prov[0].get("page_no") or prov[0].get("page")
        return int(value) if value is not None else None
    return None


def parse_pdf(
    source: Path, output: Path, *, device: str = "cpu", compile_models: bool = True
) -> tuple[dict[str, Any], list[Element], str]:
    """Use Docling's native JSON as the durable source; adapt its public document model."""
    try:
        from docling.datamodel.accelerator_options import AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.settings import settings
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise RuntimeError(
            "Docling is not installed. Create the documented Python 3.11-3.13 venv "
            "and run pip install -e ."
        ) from exc
    output.mkdir(parents=True, exist_ok=True)
    # Quality comes from Docling's full parsing pipeline, which remains enabled
    # either way. Compilation is a performance preference; default to it for a
    # patient, throughput-oriented local workflow.
    settings.inference.compile_torch_models = compile_models
    options = PdfPipelineOptions()
    options.accelerator_options = AcceleratorOptions(device=device)
    options.do_ocr = False  # research PDFs are normally born-digital; explicit OCR is a future opt-in.
    options.generate_picture_images = True
    options.generate_page_images = False
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    try:
        document = converter.convert(source).document
    except Exception as exc:
        raise RuntimeError(f"Docling could not parse {source.name}: {exc}") from exc
    raw: dict[str, Any] = document.export_to_dict()
    (output / "document.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    markdown = document.export_to_markdown()
    (output / "paper.md").write_text(markdown, encoding="utf-8")
    elements: list[Element] = []
    assets_dir = output / "assets"
    assets_dir.mkdir(exist_ok=True)
    picture_paths: dict[str, str] = {}
    table_paths: dict[str, str] = {}
    # This uses Docling's public item API. Failure to render an individual asset
    # never discards its structured JSON/caption.
    try:
        from docling_core.types.doc import PictureItem, TableItem

        picture_n = table_n = 0
        for item, _depth in document.iterate_items():
            if isinstance(item, PictureItem):
                picture_n += 1
                path = assets_dir / f"figure-{picture_n:03d}.png"
                item.get_image(document).save(path)
                picture_paths[str(getattr(item, "self_ref", ""))] = str(
                    path.relative_to(output)
                )
            elif isinstance(item, TableItem):
                table_n += 1
                path = assets_dir / f"table-{table_n:03d}.png"
                item.get_image(document).save(path)
                table_paths[str(getattr(item, "self_ref", ""))] = str(
                    path.relative_to(output)
                )
    except (AttributeError, OSError, TypeError, ValueError, RuntimeError) as exc:
        warnings.warn(
            f"Asset rendering stopped ({type(exc).__name__}). Check structured output.",
            stacklevel=2,
        )
    for item in raw.get("texts", []):
        text = item.get("text", "").strip()
        label = str(item.get("label", ""))
        if text and "equation" not in label.lower():
            elements.append(
                Element(
                    "heading" if "section_header" in label else "paragraph",
                    text,
                    _page(item),
                    source_ref=item.get("self_ref"),
                )
            )
    for table in raw.get("tables", []):
        table_text = json.dumps(table.get("data", {}), ensure_ascii=False)
        ref = table.get("self_ref")
        caption = table.get("caption") or "Table"
        if isinstance(caption, list):
            caption = " ".join(str(x) for x in caption)
        elements.append(
            Element(
                "table",
                table_text,
                _page(table),
                str(caption),
                table_paths.get(str(ref)),
                ref,
            )
        )
    for picture in raw.get("pictures", []):
        caption = picture.get("caption") or "Figure / image"
        if isinstance(caption, list):
            caption = " ".join(str(x) for x in caption)
        ref = picture.get("self_ref")
        elements.append(
            Element(
                "figure",
                str(caption),
                _page(picture),
                str(caption),
                picture_paths.get(str(ref)),
                ref,
            )
        )
    for item in raw.get("texts", []):
        if "equation" in str(item.get("label", "")).lower():
            elements.append(
                Element(
                    "equation",
                    item.get("text", ""),
                    _page(item),
                    "Equation",
                    source_ref=item.get("self_ref"),
                )
            )
    if not elements and markdown.strip():
        elements.append(Element("paragraph", markdown))
    position = {
        str(getattr(item, "self_ref", "")): i
        for i, (item, _) in enumerate(document.iterate_items())
    }
    elements.sort(key=lambda item: position.get(str(item.source_ref), len(position)))
    return raw, elements, markdown
