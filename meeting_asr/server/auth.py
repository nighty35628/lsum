from __future__ import annotations
import os
import secrets
from pathlib import Path
from urllib.parse import parse_qs


def ensure_token(path: Path) -> str:
    if path.exists():
        return path.read_text().strip()
    tok = secrets.token_urlsafe(32)
    path.write_text(tok)
    os.chmod(path, 0o600)
    return tok


def verify_token(query_str: str, expected: str) -> bool:
    if not query_str:
        return False
    qs = parse_qs(query_str)
    got = qs.get("token", [""])[0]
    return secrets.compare_digest(got, expected)
