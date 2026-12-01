import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class Article:
    title: str
    text: str


def load_articles(path: Path) -> dict[str, Article]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Входной JSON должен содержать непустой массив статей.")

    articles = {}
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip()
            for field in ("id", "title", "text")
        ):
            raise ValueError(f"В записи {number} нужны непустые строки id, title и text.")
        article_id = row["id"]
        if article_id in articles:
            raise ValueError(f"Повторный id статьи: {article_id!r}.")
        articles[article_id] = Article(title=row["title"], text=row["text"])
    return articles


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
