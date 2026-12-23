"""Debug frames, stored compactly: the large parts that repeat across frames are kept once.

Most of a saved model request is the same instructions, tools and home catalog as the request
before it. Packing replaces every value of BLOB_BYTES or more, innermost first, with a reference
to a row of trace_blob keyed by the SHA-256 of its JSON. A blob's `used` time is the latest frame
that refers to it, so frames and blobs expire together.
"""

import hashlib
import json

BLOB = "$trace_blob"
BLOB_BYTES = 2048
EXPIRED = "[expired]"


def pack(blobs: dict, value):
    """Return the value with each large part replaced by a reference; the parts go to blobs, by
    their hash, for save()."""
    if isinstance(value, dict):
        value = {key: pack(blobs, item) for key, item in value.items()}
    elif isinstance(value, list):
        value = [pack(blobs, item) for item in value]
    elif not isinstance(value, str) or len(value) < BLOB_BYTES // 4:
        return value  # A shorter string cannot reach BLOB_BYTES, even with escapes.
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode()) < BLOB_BYTES:
        return value
    digest = hashlib.sha256(text.encode()).hexdigest()
    blobs[digest] = text
    return {BLOB: digest}


def save(db, blobs: dict, now: str) -> None:
    db.executemany(
        """INSERT INTO trace_blob(hash, payload, used) VALUES (?,?,?)
        ON CONFLICT(hash) DO UPDATE SET used=MAX(used, excluded.used)""",
        [(digest, text, now) for digest, text in blobs.items()],
    )


def unpack(db, value, blobs: dict | None = None):
    """Return the value with every blob reference replaced by its stored content."""
    blobs = {} if blobs is None else blobs
    if isinstance(value, list):
        return [unpack(db, item, blobs) for item in value]
    if not isinstance(value, dict):
        return value
    digest = value.get(BLOB)
    if len(value) == 1 and isinstance(digest, str):
        if digest not in blobs:
            row = db.execute("SELECT payload FROM trace_blob WHERE hash=?", (digest,)).fetchone()
            blobs[digest] = unpack(db, json.loads(row[0]), blobs) if row else EXPIRED
        return blobs[digest]
    return {key: unpack(db, item, blobs) for key, item in value.items()}


def prune(db, cutoff: str) -> tuple[int, int]:
    """Delete frames created, and blobs last used, before the cutoff."""
    frames = db.execute("DELETE FROM trace_event WHERE created < ?", (cutoff,)).rowcount
    blobs = db.execute("DELETE FROM trace_blob WHERE used < ?", (cutoff,)).rowcount
    return frames, blobs
