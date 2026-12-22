import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    page: int
    section: str


def _section_for(text: str, current: str) -> str:
    for line in text.splitlines():
        candidate = " ".join(line.strip().split())
        if candidate.startswith("## "):
            return candidate[3:].strip()
        if not candidate or len(candidate) > 140:
            continue
        if re.match(r"^(chapter|section|appendix|annexure)\b", candidate, re.IGNORECASE):
            return candidate
        if re.match(r"^\d+(?:\.\d+){0,4}\s+\S", candidate):
            return candidate
        if candidate.isupper() and len(candidate.split()) <= 12 and len(candidate) > 4:
            return candidate.title()
    return current


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Regulations PDF not found: {pdf_path}")
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            lines: list[tuple[float, float, str, bool]] = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    content = " ".join(span["text"] for span in spans).strip()
                    if not content:
                        continue
                    if content.startswith(
                        ("Y25: B.Tech.", "Koneru Lakshmaiah Education Foundation")
                    ):
                        continue
                    heading = any(
                        8 <= span["size"] <= 10
                        and "Times" not in span["font"]
                        for span in spans
                    )
                    lines.append((line["bbox"][1], line["bbox"][0], content, heading))
            lines.sort(key=lambda item: (item[0], item[1]))
            text = "\n".join(
                f"## {content}" if heading else content
                for _, _, content, heading in lines
            )
            normalized_text = " ".join(text.split()).casefold()
            table_rows = []
            for table in page.find_tables().tables:
                for row in table.extract():
                    cells = [str(cell).strip() for cell in row if cell and str(cell).strip()]
                    row_text = " | ".join(cells)
                    if row_text and " ".join(row_text.split()).casefold() not in normalized_text:
                        table_rows.append(row_text)
            if table_rows:
                text = f"{text}\n\n" + "\n".join(table_rows)
            if text.strip():
                pages.append((page_number, text))
    if not pages:
        raise ValueError(f"No extractable text found in regulations PDF: {pdf_path}")
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 1200,
    overlap: int = 180,
) -> list[DocumentChunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")

    chunks: list[DocumentChunk] = []
    section = "Academic Regulations"
    for page_number, page_text in pages:
        headings = [
            (match.start(), match.group(1).strip())
            for match in re.finditer(r"(?m)^##\s+(.+)$", page_text)
        ]
        boundaries = [0] + [position for position, _ in headings] + [len(page_text)]
        for segment_start, segment_end in zip(boundaries, boundaries[1:]):
            heading = next(
                (title for position, title in headings if position == segment_start),
                None,
            )
            if heading:
                section = heading
            segment = page_text[segment_start:segment_end].strip()
            if not segment:
                continue
            if not heading:
                section = _section_for(segment, section)
            start = 0
            while start < len(segment):
                end = min(start + chunk_size, len(segment))
                if end < len(segment):
                    boundary = segment.rfind(" ", start + chunk_size // 2, end)
                    if boundary > start:
                        end = boundary
                text = segment[start:end].strip()
                if text:
                    chunks.append(DocumentChunk(text, page_number, section))
                if end >= len(segment):
                    break
                start = max(start + 1, end - overlap)
    return chunks
