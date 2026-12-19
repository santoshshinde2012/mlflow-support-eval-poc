"""Dataset loader and knowledge-base retrieval tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from support_eval.assistant.knowledge_base import ArticleNotFoundError, KeywordPolicyRetriever
from support_eval.data.loader import JsonDatasetLoader
from support_eval.domain.models import Dataset, HelpArticle


def test_packaged_dataset_has_30_questions_and_20_articles(dataset: Dataset) -> None:
    assert len(dataset.questions) == 30
    assert len(dataset.articles) == 20
    assert len({q.question_id for q in dataset.questions}) == 30


def test_every_question_retrieves_its_expected_article(
    dataset: Dataset, retriever: KeywordPolicyRetriever
) -> None:
    for question in dataset.questions:
        assert retriever.retrieve(question.question).article_id == question.article_id, (
            question.question_id
        )


def test_escalation_questions_are_marked(dataset: Dataset) -> None:
    ids = [q.question_id for q in dataset.questions if q.requires_escalation]
    assert ids == ["Q28", "Q29", "Q30"]


def test_unknown_question_raises(retriever: KeywordPolicyRetriever) -> None:
    with pytest.raises(ArticleNotFoundError):
        retriever.retrieve("Do you sell bicycles on the moon?")


def test_empty_article_list_rejected() -> None:
    with pytest.raises(ValueError):
        KeywordPolicyRetriever([])


def test_loader_rejects_unknown_article(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "articles": [],
                "questions": [
                    {
                        "question_id": "Q1",
                        "category": "x",
                        "article_id": "KB-999",
                        "question": "?",
                        "required_facts": [],
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="unknown articles"):
        JsonDatasetLoader(path).load()


def test_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    question = {
        "question_id": "Q1",
        "category": "x",
        "article_id": "KB-1",
        "question": "?",
        "required_facts": [],
    }
    path = tmp_path / "dup.json"
    path.write_text(
        json.dumps(
            {
                "articles": [
                    {
                        "article_id": "KB-1",
                        "title": "t",
                        "keywords": [],
                        "content": "c",
                        "answers": {},
                    }
                ],
                "questions": [question, question],
            }
        )
    )
    with pytest.raises(ValueError, match="unique"):
        JsonDatasetLoader(path).load()


def test_help_article_mappings_are_read_only() -> None:
    article = HelpArticle("KB-1", "t", (), "c", {"v1": "a"})
    with pytest.raises(TypeError):
        article.answers["v2"] = "b"  # type: ignore[index]
