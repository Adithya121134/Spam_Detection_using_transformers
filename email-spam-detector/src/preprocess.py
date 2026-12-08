"""Light-weight email text cleaning. Transformers need little preprocessing,
so we only remove noise (HTML, excessive whitespace) and keep the content."""
import html
import re

_TAG_RE = re.compile(r"<[^>]+>")
_STYLE_RE = re.compile(r"<(script|style).*?>.*?</\1>", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def clean_email(text: str, subject: str | None = None) -> str:
    """Strip HTML, unescape entities, collapse whitespace; prepend subject."""
    text = text or ""
    text = _STYLE_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _WS_RE.sub(" ", text).strip()
    if subject:
        text = f"{subject.strip()}. {text}"
    return text
