"""Wrap any assistant backend with real MLflow trace spans."""

from __future__ import annotations

from typing import Any

import mlflow
from mlflow.entities import SpanType

from support_eval.domain.models import AssistantAnswer, HelpArticle
from support_eval.domain.protocols import AssistantBackend


class TracedAssistant:
    """Adds MLflow tracing around an AssistantBackend, bound to one prompt version.

    The root span (AGENT) covers the whole answer. The lookup step is a
    RETRIEVER child span and the generation step is an LLM child span when the
    backend exposes those steps (any SupportAssistant subclass).

    Because the version is fixed on the wrapper, the root span inputs hold only
    the question. Both prompt versions then record identical inputs, which lets
    MLflow pair the rows when comparing the two evaluation runs. The version is
    stored as a trace tag instead. The instance is callable, so MLflow
    evaluation can use it directly as the prediction function.
    """

    def __init__(self, backend: AssistantBackend, prompt_version: str) -> None:
        self._backend = backend
        self._prompt_version = prompt_version

    @property
    def name(self) -> str:
        """Name of the wrapped backend."""
        return self._backend.name

    @property
    def prompt_version(self) -> str:
        """Prompt version this wrapper answers with."""
        return self._prompt_version

    def __call__(self, question: str) -> dict[str, str]:
        """Prediction function used by mlflow.genai.evaluate."""
        return self.answer(question)

    def answer(self, question: str) -> dict[str, str]:
        """Answer one question inside a traced root span."""
        return self._answer_traced(question)

    @mlflow.trace(name="support_assistant", span_type=SpanType.AGENT)
    def _answer_traced(self, question: str) -> dict[str, str]:
        prompt_version = self._prompt_version
        span = mlflow.get_current_active_span()
        if span is not None:
            span.set_attribute("prompt_version", prompt_version)
        backend: Any = self._backend
        if hasattr(backend, "lookup_policy") and hasattr(backend, "generate_response"):
            article = self._lookup(backend, question)
            text = self._generate(backend, question, article, prompt_version)
            return AssistantAnswer(
                answer=text,
                article_id=article.article_id,
                article_title=article.title,
                prompt_version=prompt_version,
            ).as_dict()
        return backend.answer(question, prompt_version).as_dict()

    @staticmethod
    @mlflow.trace(name="policy_lookup", span_type=SpanType.RETRIEVER)
    def _lookup(backend: Any, question: str) -> HelpArticle:
        return backend.lookup_policy(question)

    @staticmethod
    @mlflow.trace(name="generate_response", span_type=SpanType.LLM)
    def _generate(backend: Any, question: str, article: HelpArticle, prompt_version: str) -> str:
        return backend.generate_response(question, article, prompt_version)
