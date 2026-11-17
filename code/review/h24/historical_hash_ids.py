# Computes: keyed document identifier generation.
# Paper: MIA Exp. C and scale analyses.
# Inputs: protected inputs, not released; aggregate output included.
# Run: imported by mia_overlap.py or mia_metrics.py.
"""Keyed identifier hashing helper; never prints the original identifier."""

from __future__ import annotations

import hashlib
import hmac


def hmac_id(identifier: str | bytes, key: bytes) -> str:
    if not key:
        raise ValueError("HMAC key must not be empty")
    raw = identifier.encode("utf-8") if isinstance(identifier, str) else identifier
    return hmac.new(key, raw, hashlib.sha256).hexdigest()
