"""Shared fixtures."""

from __future__ import annotations

import pytest

from support_eval.assistant.knowledge_base import KeywordPolicyRetriever
from support_eval.assistant.prompts import StaticPromptCatalog
from support_eval.data.loader import JsonDatasetLoader
from support_eval.domain.models import Dataset


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return JsonDatasetLoader().load()


@pytest.fixture(scope="session")
def retriever(dataset: Dataset) -> KeywordPolicyRetriever:
    return KeywordPolicyRetriever(dataset.articles)


@pytest.fixture(scope="session")
def prompts() -> StaticPromptCatalog:
    return StaticPromptCatalog()
