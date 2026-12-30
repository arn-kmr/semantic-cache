"""Should this question use the cache at all?

These are simple English patterns. They catch common cases, not every case, so clients that
know their question is personal should send "use_cache": false.
"""

import re

# Checked from top to bottom. The first match is the reason we report.
RULES = {
    # A person in crisis needs a fresh answer to their own words.
    "safety": r"\bsuicid\w*|\bself[- ]harm|\b(?:kill|hurt|harm)(?:ing)? myself\b|\bend my life\b"
    r"|\boverdos\w*",
    # Data that identifies a person: email, long numbers (phone, card), order numbers.
    "personal": r"[\w.+-]+@[\w-]+\.\w+|(?<![a-z0-9])(?:\d[ -]?){8,}\d(?![a-z0-9])"
    r"|\b(?:order|invoice|ticket|account|booking)\s*(?:number|no\.?|id)?\s*[:#]?\s*"
    r"(?=[a-z-]*\d)[a-z0-9-]{4,}"
    # Questions about the state of one person. "How do I cancel my order?" is general,
    # but "Where is my order?" has another answer for everybody.
    r"|\b(?:where is|where's|when will|what is|what's|what was|how much|how many|show me)\b"
    r".{0,20}\bmy\b|\bwho am i\b|\bi(?:'m| am) \d+",
    # The right answer changes quickly.
    "time_sensitive": r"\b(?:today|tonight|tomorrow|yesterday|right now|currently|at the moment"
    r"|this (?:morning|evening|week|month|year)|latest|breaking news|weather|forecast"
    r"|live score|stock price|exchange rate|what time is it"
    r"|current (?:price|time|date|rate|score|status))\b",
    # People expect something new every time. "How do I write a song?" is a normal question.
    "creative": r"^(?!.*\bhow\b).*\b(?:write|compose|create|generate|invent|make up|tell)\b.{0,30}"
    r"\b(?:poem|story|joke|song|lyrics|haiku|slogans?|names|essay)\b|\bsurprise me\b"
    r"|\bbrainstorm\b",
}
COMPILED = {
    reason: re.compile(pattern, re.IGNORECASE) for reason, pattern in RULES.items()
}


def bypass_reason(prompt: str) -> str | None:
    """Why this question must not use the cache, or None if it may."""
    text = prompt.replace("\u2019", "'")  # phones type a curly apostrophe
    for reason, pattern in COMPILED.items():
        if pattern.search(text):
            return reason
    return None
