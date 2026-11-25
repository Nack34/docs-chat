import re
import unicodedata


def normalize(text: str) -> str:
    """Lowercase and strip accents, so 'Cancelación' matches 'cancelacion'."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text)
