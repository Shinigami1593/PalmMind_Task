from io import BytesIO
from pathlib import Path


from pypdf import PdfReader
from pypdf.errors import PyPdfError


SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})

class ExtractionError(ValueError):
    """Raised when an error occurs during text extraction from a document."""

def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except PyPdfError as exc:
        raise ExtractionError("The PDF is corrupted or encrypted.") from exc


def _extract_txt(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError("The text file must be UTF-8 encoded.") from exc


def extract_text(filename: str, content: bytes) -> str:
    """Return the text of a PDF or TXT file.

    Raises:
        ExtractionError: If the type is unsupported or no text is found.
    """
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ExtractionError("Only .pdf and .txt files are supported.")

    text = _extract_pdf(content) if extension == ".pdf" else _extract_txt(content)
    text = text.strip()
    if not text:
        raise ExtractionError("No extractable text found in the file.")
    return text