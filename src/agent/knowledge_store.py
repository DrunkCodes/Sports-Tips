from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_\-]", "", name.lower().strip()) or "general"


class KnowledgeStore:
    """
    Plain-Markdown persistent knowledge base stored inside the mounted `data/knowledge/` directory
    so learned league notes and weekly lessons survive Docker image rebuilds.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.leagues_dir = base_dir / "leagues"
        self.leagues_dir.mkdir(parents=True, exist_ok=True)
        self.lessons_path = base_dir / "lessons.md"

    def league_file(self, league_id: str) -> Path:
        return self.leagues_dir / f"{_safe_slug(league_id)}.md"

    def read_league_notes(self, league_id: str) -> str:
        p = self.league_file(league_id)
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8").strip()

    def append_league_note(self, league_id: str, note: str, source: str = "admin") -> Path:
        p = self.league_file(league_id)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        clean_note = note.strip().replace("\n", " ")
        if not p.exists():
            header = f"# League Intelligence Notes: {league_id}\n\n"
            p.write_text(header, encoding="utf-8")
        with p.open("a", encoding="utf-8") as fh:
            fh.write(f"- [{ts}] ({source}) {clean_note}\n")
        return p

    def read_lessons(self, max_chars: int = 3500) -> str:
        if not self.lessons_path.exists():
            return ""
        txt = self.lessons_path.read_text(encoding="utf-8").strip()
        return txt[-max_chars:] if len(txt) > max_chars else txt

    def append_lesson(self, title: str, detail: str) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if not self.lessons_path.exists():
            self.lessons_path.write_text("# Verified System Lessons\n\n", encoding="utf-8")
        with self.lessons_path.open("a", encoding="utf-8") as fh:
            fh.write(f"## [{ts}] {title.strip()}\n{detail.strip()}\n\n")
        return self.lessons_path
