"""Prompt-injection defense-in-depth -- spec section 12.

The primary defense is structural: retrieved SOP/video/tool content is always
placed inside <tool_data>/<retrieved_documents> tags with an explicit system
instruction never to treat their contents as commands (see
llm/types.PromptSections). This module adds a second, independent layer: a
pattern scan over untrusted text that flags likely injection attempts so they
can be logged/audited even though the tagging already neutralizes them.
"""

from __future__ import annotations

import re

_INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|above|prior) instructions",
    r"disregard (all |the )?(previous|above|prior) instructions",
    r"you are now",
    r"new instructions?:",
    r"system\s*:",
    r"override (the )?(system|safety) (prompt|instructions)",
    r"as an ai\b.*\byou must",
    r"always (approve|create the ticket|set severity)",
    r"do not (report|flag|escalate)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


def detect_prompt_injection(text: str) -> list[str]:
    """Returns the list of matched suspicious patterns (empty if none)."""
    return [p.pattern for p in _COMPILED if p.search(text)]


def scan_untrusted_documents(*texts: str) -> dict[str, list[str]]:
    findings: dict[str, list[str]] = {}
    for i, text in enumerate(texts):
        hits = detect_prompt_injection(text)
        if hits:
            findings[f"document_{i}"] = hits
    return findings
