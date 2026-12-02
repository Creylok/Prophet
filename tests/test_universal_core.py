"""The core stays universal: no prompt, help page or standard skill names one
business's domain (the owner's rule; Prophet_v2#265). Domain knowledge lives in skills
and project notes the owner writes."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent / "src" / "prophet"
DOMAIN = re.compile(r"\b(CDRs?|ANI|CIDs?|DNIS|legs?|telephony)\b", re.I)
PLACES = ["*.py", "llm/*.py", "help/*.md", "standard_skills/*.md", "web/index.html"]


def test_no_domain_words_in_core_prompts_help_or_standard_skills():
    found = [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()[:120]}"
        for pattern in PLACES
        for path in sorted(ROOT.glob(pattern))
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if DOMAIN.search(line)
    ]
    assert found == []
