from __future__ import annotations
from typing import Any


# Events are plain dicts for JSON serialization — keep schema in spec §8.
Event = dict[str, Any]
