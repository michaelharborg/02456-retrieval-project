"""On-disk cache for the expensive part of building a retriever (index or passage embeddings).

A cache file is named after a fingerprint of everything its contents depend on (the corpus text and ids,
the retriever settings, the model weights), so a changed corpus, parameter or checkpoint never reuses a
stale file; it just builds a new one.
"""
import hashlib
import os
import pickle

CACHE_VERSION = "1"


def fingerprint(documents, *parts) -> str:
    """Hash the ids and texts of `documents` (a list of Document) together with extra settings."""
    digest = hashlib.sha256(CACHE_VERSION.encode())
    for part in parts:
        digest.update(repr(part).encode())
        digest.update(b"\x00")
    for document in documents:
        digest.update(str(document.GetId()).encode())
        digest.update(b"\x00")
        digest.update(document.GetText().encode())
        digest.update(b"\x01")
    return digest.hexdigest()[:24]


def file_identity(path: str) -> str:
    """Cheap stand-in for hashing a big file: name, size and modification time."""
    stat = os.stat(path)
    return f"{os.path.basename(path)}:{stat.st_size}:{stat.st_mtime_ns}"


def cache_path(cache_dir: str, name: str, key: str, suffix: str = ".pkl") -> str:
    return os.path.join(cache_dir, f"{name}-{key}{suffix}")


def load_pickle(path: str):
    """Return the cached object, or None when it is missing or unreadable."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except (OSError, pickle.UnpicklingError, EOFError):
        return None


def save_pickle(path: str, obj) -> None:
    _write_atomically(path, lambda f: pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL))


def _write_atomically(path: str, write) -> None:
    """Write to a temp file and rename, so an interrupted run never leaves a half-written cache."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temp = f"{path}.tmp{os.getpid()}"
    try:
        with open(temp, "wb") as f:
            write(f)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
