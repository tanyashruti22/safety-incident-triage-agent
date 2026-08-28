from safety_agent.rag.chunking import parse_sop_markdown

SAMPLE = """# SOP-999: Sample Procedure

## 1. Purpose
Purpose text here.

## 2. Scope
Scope text here.
"""


def test_parses_title_and_sections():
    chunks = parse_sop_markdown("sample", SAMPLE, source="sample.md")
    assert len(chunks) == 2
    assert chunks[0].title == "SOP-999: Sample Procedure"
    assert chunks[0].section == "1. Purpose"
    assert "Purpose text here." in chunks[0].chunk_text
    assert chunks[1].section == "2. Scope"


def test_chunk_doc_ids_are_unique_and_stable():
    chunks = parse_sop_markdown("sample", SAMPLE, source="sample.md")
    ids = [c.doc_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "sample#0"


def test_handles_no_sections_gracefully():
    chunks = parse_sop_markdown("empty", "# Just a title\nsome text no sections", source="empty.md")
    assert chunks == []
