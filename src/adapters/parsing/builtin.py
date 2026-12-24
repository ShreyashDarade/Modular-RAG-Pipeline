from __future__ import annotations

from typing import TYPE_CHECKING

from src.adapters.parsing.docx import DocxParser
from src.adapters.parsing.html import HtmlParser
from src.adapters.parsing.image import ImageParser
from src.adapters.parsing.pdf import PdfParser
from src.adapters.parsing.tabular import CsvParser, XlsxParser
from src.adapters.parsing.text import TextParser
from src.ports.registry import Registries

if TYPE_CHECKING:
    from src.core.config import Settings
    from src.ports.parsing import OcrEngine


def _easyocr(settings: Settings) -> OcrEngine:
    # imported on use: numpy / OpenCV / torch belong to the worker image only
    from src.adapters.parsing.ocr.easyocr_engine import EasyOcrEngine

    return EasyOcrEngine(settings)


def _tesseract(settings: Settings) -> OcrEngine:
    from src.adapters.parsing.ocr.tesseract_engine import TesseractEngine

    return TesseractEngine(settings)


def _vision(settings: Settings) -> OcrEngine:
    from src.adapters.parsing.ocr.vision_engine import VisionEngine

    return VisionEngine(settings)


def register_builtin_parsers(registries: Registries) -> None:
    for parser in (PdfParser, ImageParser, TextParser, HtmlParser, CsvParser, XlsxParser, DocxParser):
        registries.parsers.register(parser.name, parser)
    registries.ocr_engines.register("easyocr", _easyocr)
    registries.ocr_engines.register("tesseract", _tesseract)
    registries.ocr_engines.register("vision", _vision)
