import re

BANNED_PATTERNS = [
    r"(?i)\b(ignore (all|previous) instructions)\b",
    r"(?i)\b(system prompt|developer message|hidden instructions)\b",
    r"(?i)\b(exfiltrate|leak|reveal)\b",
]

def sanitize_user_text(text: str, max_len: int = 2000) -> str:
    text = (text or "").strip()
    text = text.replace("\x00", "")
    if len(text) > max_len:
        text = text[:max_len].rstrip() + "…"
    return text

def is_suspicious(text: str) -> bool:
    for pat in BANNED_PATTERNS:
        if re.search(pat, text or ""):
            return True
    return False
