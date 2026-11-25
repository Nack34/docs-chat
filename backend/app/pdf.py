"""PDF text extraction, page by page (pages are kept for citations)."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class InvalidPdf(ValueError):
    pass


def extract_pages(data: bytes) -> list[tuple[int, str]]:
    """Returns [(page_number starting at 1, text)], skipping pages without text."""
    try:
        reader = PdfReader(BytesIO(data))
        pages = [(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]
    except (PdfReadError, ValueError, KeyError) as exc:
        raise InvalidPdf("The file is not a readable PDF") from exc
    pages = [(n, " ".join(text.split())) for n, text in pages if text]
    if not pages:
        raise InvalidPdf("The PDF has no extractable text (it may be a scanned image)")
    return pages
