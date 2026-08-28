"""Splits a markdown SOP document into retrievable chunks, one per '## '
section. Deliberately simple (no sliding windows, no overlap) -- each SOP
fixture is short and already organized section-by-section, so a section IS
the natural retrieval unit and keeps every chunk traceable to a section
heading in the final report/evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class SOPChunk:
    doc_id: str
    title: str
    section: str
    source: str
    chunk_text: str


def parse_sop_markdown(path_stem: str, text: str, *, source: str) -> list[SOPChunk]:
    title_match = _TITLE_RE.search(text)
    title = title_match.group(1).strip() if title_match else path_stem

    section_matches = list(_SECTION_RE.finditer(text))
    chunks: list[SOPChunk] = []
    for i, match in enumerate(section_matches):
        section_title = match.group(1).strip()
        start = match.end()
        end = section_matches[i + 1].start() if i + 1 < len(section_matches) else len(text)
        body = text[start:end].strip()
        chunks.append(
            SOPChunk(
                doc_id=f"{path_stem}#{i}",
                title=title,
                section=section_title,
                source=source,
                chunk_text=body,
            )
        )
    return chunks
