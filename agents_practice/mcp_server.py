import argparse
from pathlib import Path

from groq import APIError
from mcp.server.fastmcp import FastMCP

from .data import Article, load_articles, write_json
from .models import DEFAULT_MODEL, api_error_message, chat_model, summarize


def build_server(input_path: Path, output_path: Path, model: str) -> FastMCP:
    server = FastMCP("articles")
    summarizer = chat_model(model, max_tokens=1024)
    articles: dict[str, Article] | None = None
    summaries: dict[str, str] = {}

    @server.tool()
    def read_articles() -> dict[str, list[dict[str, str]]]:
        """Прочитай входной JSON и верни полный список идентификаторов и заголовков."""
        nonlocal articles
        if articles is None:
            articles = load_articles(input_path)
        return {
            "articles": [
                {"id": article_id, "title": article.title}
                for article_id, article in articles.items()
            ]
        }

    @server.tool()
    async def summarize_article(article_id: str) -> dict[str, str | list[str]]:
        """Суммаризируй одну статью по её точному id из read_articles."""
        if articles is None:
            raise ValueError("Сначала вызови read_articles.")
        if article_id not in articles:
            raise ValueError(f"В JSON нет статьи с id {article_id!r}.")
        if article_id not in summaries:
            try:
                summaries[article_id] = await summarize(summarizer, articles[article_id])
            except APIError as error:
                raise RuntimeError(api_error_message(error)) from None
        return {
            "id": article_id,
            "status": "summarized",
            "remaining_ids": [key for key in articles if key not in summaries],
        }

    @server.tool()
    def save_summaries() -> dict[str, int]:
        """Сохрани итоговый JSON после суммаризации всех статей из read_articles."""
        if articles is None:
            raise ValueError("Сначала вызови read_articles.")
        missing = [article_id for article_id in articles if article_id not in summaries]
        if missing:
            raise ValueError(f"Нужно суммаризировать статьи: {', '.join(missing)}.")
        rows = [
            {"id": article_id, "title": article.title, "summary": summaries[article_id]}
            for article_id, article in articles.items()
        ]
        write_json(output_path, rows)
        return {"count": len(rows)}

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Сервер инструментов MCP для статей.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны быть разными файлами.")
    build_server(args.input, args.output, args.model).run(transport="stdio")


if __name__ == "__main__":
    main()
