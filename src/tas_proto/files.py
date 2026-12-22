import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def staged(output):
    """Publish a complete file atomically. Cache and output share a volume."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("TAS_CACHE_DIR", Path.cwd() / ".cache")) / "tmp"
    cache.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=cache)
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(output, value, *, indent=None):
    with staged(output) as temp:
        temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent,
                                   separators=(",", ":")), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
