"""Load the synthetic help-desk dataset from JSON."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from support_eval.domain.models import Dataset, HelpArticle, SupportQuestion

DEFAULT_DATASET = "support_questions.json"


class JsonDatasetLoader:
    """Loads articles and questions from a JSON file.

    When no path is given, the packaged synthetic dataset is used.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path

    def load(self) -> Dataset:
        """Read and validate the dataset."""
        raw = json.loads(self._read_text())
        articles = tuple(self._article(item) for item in raw["articles"])
        questions = tuple(self._question(item) for item in raw["questions"])
        article_ids = {article.article_id for article in articles}
        missing = sorted({q.article_id for q in questions} - article_ids)
        if missing:
            raise ValueError(f"Questions reference unknown articles: {missing}")
        ids = [q.question_id for q in questions]
        if len(ids) != len(set(ids)):
            raise ValueError("Question ids must be unique")
        return Dataset(articles=articles, questions=questions)

    def _read_text(self) -> str:
        if self._path is not None:
            return self._path.read_text(encoding="utf-8")
        return resources.files("support_eval.data").joinpath(DEFAULT_DATASET).read_text("utf-8")

    @staticmethod
    def _article(item: dict[str, Any]) -> HelpArticle:
        defects = {
            version: item[key]
            for version, key in (("v1", "v1_defect"), ("v2", "v2_defect"))
            if key in item
        }
        return HelpArticle(
            article_id=item["article_id"],
            title=item["title"],
            keywords=tuple(item["keywords"]),
            content=item["content"],
            answers=dict(item["answers"]),
            defects=defects,
        )

    @staticmethod
    def _question(item: dict[str, Any]) -> SupportQuestion:
        return SupportQuestion(
            question_id=item["question_id"],
            category=item["category"],
            article_id=item["article_id"],
            question=item["question"],
            required_facts=tuple(item["required_facts"]),
            forbidden_facts=tuple(item.get("forbidden_facts", ())),
            requires_escalation=bool(item.get("requires_escalation", False)),
        )
