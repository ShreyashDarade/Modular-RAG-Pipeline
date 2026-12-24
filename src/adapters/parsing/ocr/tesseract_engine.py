"""Tesseract-backed ``OcrEngine``: light (no torch), and any language whose traineddata is installed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.adapters.parsing.language import detect_language
from src.adapters.parsing.ocr.cleanup import clean_ocr_text
from src.adapters.parsing.ocr.image_ops import decode_image, deskew_image, limit_side
from src.core.errors import ConfigError
from src.ports.parsing import OcrResult

if TYPE_CHECKING:
    from src.core.config import Settings

#: Tesseract's own codes for the languages whose ISO 639-1 code differs from them.
_CODES = {
    "en": "eng", "hi": "hin", "mr": "mar", "bn": "ben", "gu": "guj", "ta": "tam", "te": "tel", "kn": "kan",
    "ml": "mal", "pa": "pan", "ur": "urd", "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "pt": "por",
    "nl": "nld", "ru": "rus", "ar": "ara", "ja": "jpn", "ko": "kor", "zh": "chi_sim",
}  # fmt: skip


class TesseractEngine:
    def __init__(self, settings: Settings) -> None:
        try:
            import pytesseract
        except ImportError as exc:
            raise ConfigError("OCR_ENGINE=tesseract needs: pip install 'ai-rag-info[tesseract]'") from exc
        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        try:
            installed = set(pytesseract.get_languages(config=""))
        except (pytesseract.TesseractNotFoundError, OSError) as exc:
            raise ConfigError("the tesseract program was not found: install it or set TESSERACT_CMD") from exc
        self._languages = {lang: _CODES.get(lang, lang) for lang in settings.supported_ocr_languages}
        missing = sorted(set(self._languages.values()) - installed)
        if missing:
            raise ConfigError(f"tesseract has no language data for: {', '.join(missing)}")
        self._tesseract: Any = pytesseract
        self._max_side = settings.ocr_max_side

    def read(self, image: bytes, language_hint: str | None) -> OcrResult:
        codes = self._languages[language_hint] if language_hint else "+".join(self._languages.values())
        pixels = deskew_image(limit_side(decode_image(image), self._max_side))
        data = self._tesseract.image_to_data(pixels, lang=codes, output_type=self._tesseract.Output.DICT)
        lines: dict[tuple[int, int, int], list[str]] = {}
        weighted = total = 0.0
        for i, word in enumerate(data["text"]):
            confidence = float(data["conf"][i])
            if not word.strip() or confidence < 0:
                continue
            lines.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(word)
            weighted += confidence * len(word)
            total += len(word)
        text = "\n".join(" ".join(words) for words in lines.values())
        language = language_hint or detect_language(text) or "en"
        return OcrResult(
            text=clean_ocr_text(text, language=language),
            language=language,
            confidence=weighted / total / 100 if total else 0.0,
        )

    def close(self) -> None:
        return None
