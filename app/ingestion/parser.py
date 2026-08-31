"""Parses source documents into a list of page/section-level text blocks with metadata.

Keeping page-level granularity here (rather than flattening straight to one big string)
matters because the chunker and the final citations both need to know which page a
piece of text came from.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import docx


@dataclass
class ParsedPage:
    text: str
    page_number: int
    source: str
    extra: dict = field(default_factory=dict)


def parse_document(path: str | Path) -> list[ParsedPage]:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _parse_pdf(path)
    elif suffix == ".docx":
        return _parse_docx(path)
    elif suffix in (".md", ".txt"):
        return _parse_plaintext(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _parse_pdf(path: Path) -> list[ParsedPage]:
    pages: list[ParsedPage] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue
            pages.append(
                ParsedPage(text=text, page_number=i + 1, source=path.name)
            )
    return pages


def _parse_docx(path: Path) -> list[ParsedPage]:
    """docx has no native page concept, so we treat each top-level heading
    section as a pseudo-page for citation purposes."""
    document = docx.Document(str(path))
    sections: list[list[str]] = [[]]

    for para in document.paragraphs:
        if para.style.name.startswith("Heading") and sections[-1]:
            sections.append([])
        if para.text.strip():
            sections[-1].append(para.text)

    pages = []
    for i, section_lines in enumerate(sections):
        text = "\n".join(section_lines).strip()
        if text:
            pages.append(ParsedPage(text=text, page_number=i + 1, source=path.name))
    return pages


def _parse_plaintext(path: Path) -> list[ParsedPage]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Split on markdown h1/h2 headers into pseudo-pages; fall back to whole file.
    import re

    sections = re.split(r"\n(?=#{1,2}\s)", text)
    pages = []
    for i, section in enumerate(sections):
        section = section.strip()
        if section:
            pages.append(ParsedPage(text=section, page_number=i + 1, source=path.name))
    if not pages:
        pages = [ParsedPage(text=text, page_number=1, source=path.name)]
    return pages


def parse_folder(folder: str | Path) -> list[ParsedPage]:
    folder = Path(folder)
    all_pages: list[ParsedPage] = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in (".pdf", ".docx", ".md", ".txt"):
            all_pages.extend(parse_document(f))
    return all_pages
