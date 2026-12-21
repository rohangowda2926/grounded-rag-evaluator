"""Read a bounded local folder of Markdown or plain text documents."""

import hashlib
from pathlib import Path
import re

MAX_FILES = 100
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 5_000_000


def load_text_folder(folder: str | Path) -> list[dict]:
    root = Path(folder).resolve()
    if not root.is_dir():
        raise ValueError(f"Not a document folder: {folder}")
    paths = sorted(p for p in root.rglob("*")
                   if p.is_file() and not p.is_symlink()
                   and p.suffix.lower() in {".md", ".txt"})
    if not paths or len(paths) > MAX_FILES:
        raise ValueError(f"Folder must contain 1 to {MAX_FILES} Markdown/text files")
    total = 0
    docs = []
    for path in paths:
        size = path.stat().st_size
        total += size
        if size > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError("Document folder exceeds byte limits")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        relative = path.relative_to(root).as_posix()
        slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-") or "doc"
        digest = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:10]
        title = next((line[2:].strip() for line in text.splitlines()
                      if line.startswith("# ") and line[2:].strip()), path.stem)
        docs.append({"id": f"{slug}-{digest}", "title": title,
                     "text": text, "source": relative})
    if not docs:
        raise ValueError("Folder contains no nonempty documents")
    return docs
