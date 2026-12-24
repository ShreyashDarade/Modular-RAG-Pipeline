from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.adapters.parsing.language import detect_language
from src.core.errors import ParseError, ProviderUnavailableError
from src.ports.parsing import ImageRef, ParsedUnit, ParseOptions, TableBlock, TextBlock

if TYPE_CHECKING:
    from src.core.config import Settings


def _is_scanned(page: Any, text: str, min_chars: int) -> bool:
    """No usable text layer although there is something to see on the page."""
    stripped = "".join(text.split())
    unreadable = stripped.count("\ufffd") > len(stripped) * 0.2
    if len(stripped) >= min_chars and not unreadable:
        return False
    if not page.get_images(full=True):
        return unreadable
    # a sparse page with a small picture is a sparse page; a scan covers most of it
    covered = max((abs(page.get_image_bbox(i).get_area()) for i in page.get_images(full=True)), default=0.0)
    return unreadable or covered > abs(page.rect.get_area()) * 0.4


def _by_columns(page: Any) -> str:
    """The page's text in reading order: a line that crosses the middle of the page (a title, a paragraph of a
    single-column page) ends the columns above it; between two such lines, the left column is read before the
    right one. Works on lines because PyMuPDF often merges neighbouring columns into one block."""
    lines: list[tuple[float, float, float, int, str]] = []
    for number, block in enumerate(page.get_text("dict")["blocks"]):
        for line in block.get("lines", ()):
            text = "".join(span["text"] for span in line["spans"])
            if text.strip():
                x0, y0, x1, _ = line["bbox"]
                lines.append((y0, x0, x1, number, text))
    middle = (page.rect.x0 + page.rect.x1) / 2
    slack = page.rect.width * 0.02
    ordered: list[tuple[int, str]] = []
    left: list[tuple[int, str]] = []
    right: list[tuple[int, str]] = []
    for _, x0, x1, number, text in sorted(lines, key=lambda entry: entry[:2]):
        if x0 < middle - slack and x1 > middle + slack:
            ordered += [*left, *right, (number, text)]
            left, right = [], []
        else:
            (left if (x0 + x1) / 2 <= middle else right).append((number, text))
    ordered += [*left, *right]
    result = ""
    previous: int | None = None
    for number, text in ordered:  # an empty line between blocks keeps the paragraphs apart
        result += ("" if previous is None else "\n" if number == previous else "\n\n") + text.strip()
        previous = number
    return result


class PdfParser:
    """PyMuPDF. One unit per page: text, detected tables (as markdown) and embedded images.

    Streams page by page and closes the file when done. An image that appears on many pages
    (a logo, a letterhead) is returned once - whether it is one shared object or many identical
    copies - and images smaller than ``ocr_min_image_side`` are
    skipped - both save a large amount of OCR time on typical documents.

    A page whose text layer is missing or unreadable (a scan) is rendered and handed to OCR as one image;
    see :class:`~src.core.specs.ParsingSpec` for the strategies.
    """

    name = "pdf"
    extensions = frozenset({".pdf"})

    def __init__(self, settings: Settings) -> None:
        self._extract_tables = settings.pdf_extract_tables
        self._min_side = settings.ocr_min_image_side

    def iter_units(self, path: Path, options: ParseOptions) -> Iterator[ParsedUnit]:
        try:
            import pymupdf
        except ImportError as exc:
            raise ProviderUnavailableError(
                "PDF parsing needs PyMuPDF: pip install 'ai-rag-info[worker]'"
            ) from exc
        try:
            document: Any = pymupdf.open(path)  # PyMuPDF ships no type information
        except Exception as exc:  # pymupdf raises its own FileDataError/EmptyFileError
            raise ParseError(f"{path.name}: cannot open PDF: {exc}") from exc
        with document:
            if document.needs_pass:
                raise ParseError(f"{path.name}: PDF is password protected")
            seen_xrefs: set[int] = set()
            seen_content: set[str] = set()
            for number, page in enumerate(document, start=1):
                unit = ParsedUnit(unit=number)
                text = _by_columns(page) if options.strategy == "layout" else page.get_text("text")
                if options.strategy == "fast":
                    if text.strip():
                        unit.texts.append(TextBlock(text=text, language=detect_language(text)))
                    yield unit
                    continue
                if options.strategy == "ocr" or _is_scanned(page, text, options.min_page_chars):
                    if options.strategy != "ocr" and text.strip() and "\ufffd" not in text:
                        unit.texts.append(TextBlock(text=text, language=detect_language(text)))
                    data = page.get_pixmap(dpi=options.ocr_dpi).tobytes("png")
                    unit.images.append(ImageRef(label=f"pdf-page-{number}", data=data))
                    yield unit
                    continue
                if text.strip():
                    unit.texts.append(TextBlock(text=text, language=detect_language(text)))
                if self._extract_tables:
                    unit.tables.extend(self._tables(page, path, number))
                for index, image in enumerate(page.get_images(full=True), start=1):
                    xref = image[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    info = document.extract_image(xref)
                    if not info or min(info["width"], info["height"]) < self._min_side:
                        continue
                    # producers often embed one logo under several object numbers: dedupe by content too
                    digest = hashlib.sha256(info["image"]).hexdigest()
                    if digest in seen_content:
                        continue
                    seen_content.add(digest)
                    unit.images.append(ImageRef(label=f"pdf-page-{number}-img-{index}", data=info["image"]))
                yield unit

    def _tables(self, page: Any, path: Path, number: int) -> list[TableBlock]:
        try:
            found = page.find_tables().tables
            frames = [table.to_pandas() for table in found]
        except Exception as exc:
            raise ParseError(
                f"{path.name}: table detection failed on page {number}: {exc} "
                "(set PDF_EXTRACT_TABLES=false to skip table extraction)"
            ) from exc
        blocks = []
        for frame in frames:
            if frame.empty:
                continue
            columns = [str(c) for c in frame.columns]
            language = detect_language(" ".join(map(str, frame.to_numpy().ravel())))
            blocks.append(
                TableBlock(
                    markdown=frame.to_markdown(index=False),
                    summary=f"Table with {len(frame)} rows and columns: {', '.join(columns[:5])}",
                    columns=tuple(columns[:20]),
                    row_count=len(frame),
                    language=language,
                )
            )
        return blocks
