"""Keyword-based help article lookup."""

from __future__ import annotations

import re
from collections.abc import Sequence

from support_eval.domain.models import HelpArticle

_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def normalize(text: str) -> str:
    """Lower-case text and collapse whitespace for reliable matching."""
    return " ".join(_WORD.findall(text.lower().replace("'", "")))


class ArticleNotFoundError(LookupError):
    """Raised when no help article matches a question."""


class KeywordPolicyRetriever:
    """Finds the help article whose keywords best match the question.

    Longer keyword phrases score higher, so specific phrases such as
    "delivery address" win over generic words.
    """

    def __init__(self, articles: Sequence[HelpArticle]) -> None:
        if not articles:
            raise ValueError("At least one help article is required")
        self._articles = tuple(articles)

    def retrieve(self, question: str) -> HelpArticle:
        """Return the best matching article or raise ArticleNotFoundError."""
        text = f" {normalize(question)} "
        best: HelpArticle | None = None
        best_score = 0
        for article in self._articles:
            score = sum(
                len(normalize(keyword).split())
                for keyword in article.keywords
                if f" {normalize(keyword)} " in text
            )
            if score > best_score:
                best, best_score = article, score
        if best is None:
            raise ArticleNotFoundError(f"No help article matches: {question!r}")
        return best
