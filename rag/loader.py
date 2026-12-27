"""Step 1 - Load the six FinBase PDFs page by page with pypdf."""
import logging
from pathlib import Path

from pypdf import PdfReader

from .config import CATEGORIES, DATA_DIR

logging.getLogger("pypdf").setLevel(logging.ERROR)  # the PDFs have a harmless xref warning


def load_pdf(path: Path) -> list[dict]:
    """Return one record per page: {"text", "source", "page", "category", "category_label"}."""
    category, label = CATEGORIES.get(path.name, ("general", "General"))
    reader = PdfReader(str(path))
    return [
        {"text": page.extract_text() or "", "source": path.name, "page": i + 1,
         "category": category, "category_label": label}
        for i, page in enumerate(reader.pages)
    ]


def load_all(data_dir: Path = DATA_DIR) -> list[dict]:
    pages = []
    for pdf in sorted(data_dir.glob("*.pdf")):
        pages.extend(load_pdf(pdf))
    return pages
