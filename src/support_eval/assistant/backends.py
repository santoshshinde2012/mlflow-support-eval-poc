"""Assistant backends.

Both backends implement the AssistantBackend protocol, so the evaluation and
tracing code never changes when the backend changes (Open/Closed and Liskov
Substitution Principles).

* RuleBasedSupportAssistant is deterministic and needs no API key.
* OpenAICompatibleBackend calls any OpenAI-compatible chat endpoint.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Protocol

from support_eval.domain.models import AssistantAnswer, HelpArticle
from support_eval.domain.protocols import PolicyRetriever, PromptCatalog, ResponseGenerator

GREETING = "Hello! Thanks for reaching out to our support team."
CLOSING = (
    "I hope this helps. If you have any other questions, just reply here and "
    "we will be happy to help."
)
CITATION_PREFIX = "Reference:"


class RuleBasedResponseGenerator:
    """Deterministic generator that imitates how each prompt version answers.

    The answer text for each article and version lives in the dataset. The
    version style is then applied: v1 adds a greeting and a closing offer, and
    v2 cites the help article id.
    """

    def generate(
        self, question: str, article: HelpArticle, prompt_template: str, prompt_version: str
    ) -> str:
        """Return the styled answer for the article and prompt version."""
        del question, prompt_template
        try:
            body = article.answers[prompt_version]
        except KeyError as exc:
            raise ValueError(
                f"Article {article.article_id} has no answer for {prompt_version}"
            ) from exc
        if prompt_version == "v1":
            return f"{GREETING} {body} {CLOSING}"
        return f"{body} {CITATION_PREFIX} {article.article_id}."


class SupportAssistant:
    """Two-step assistant: look up the help article, then write the answer.

    Each step is recorded as its own MLflow span when tracing is enabled by the
    traced wrapper in the tracking package.
    """

    def __init__(
        self,
        retriever: PolicyRetriever,
        generator: ResponseGenerator,
        prompts: PromptCatalog,
        name: str,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._prompts = prompts
        self._name = name

    @property
    def name(self) -> str:
        """Backend name."""
        return self._name

    def lookup_policy(self, question: str) -> HelpArticle:
        """Retrieval step: find the help article for the question."""
        return self._retriever.retrieve(question)

    def generate_response(self, question: str, article: HelpArticle, prompt_version: str) -> str:
        """Generation step: write the answer from the article."""
        template = self._prompts.template(prompt_version)
        return self._generator.generate(question, article, template, prompt_version)

    def answer(self, question: str, prompt_version: str) -> AssistantAnswer:
        """Answer one question."""
        article = self.lookup_policy(question)
        text = self.generate_response(question, article, prompt_version)
        return AssistantAnswer(
            answer=text,
            article_id=article.article_id,
            article_title=article.title,
            prompt_version=prompt_version,
        )


class RuleBasedSupportAssistant(SupportAssistant):
    """Local, deterministic assistant used by default. Needs no API key."""

    def __init__(self, retriever: PolicyRetriever, prompts: PromptCatalog) -> None:
        super().__init__(retriever, RuleBasedResponseGenerator(), prompts, "rule-based")


class ChatClient(Protocol):
    """Minimal chat completion client used by the OpenAI-compatible backend."""

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant message text."""
        ...


class HttpChatClient:
    """Calls an OpenAI-compatible chat completions endpoint over HTTP."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Send the messages and return the first choice content."""
        import httpx

        response = httpx.post(
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": self._model, "messages": messages, "temperature": 0},
            timeout=self._timeout,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        return str(payload["choices"][0]["message"]["content"]).strip()


class LLMResponseGenerator:
    """Generator that sends the rendered prompt to a chat model."""

    def __init__(self, client: ChatClient) -> None:
        self._client = client

    def generate(
        self, question: str, article: HelpArticle, prompt_template: str, prompt_version: str
    ) -> str:
        """Render the prompt and return the model's answer."""
        from support_eval.assistant.prompts import render_prompt

        del prompt_version
        prompt = render_prompt(prompt_template, question, article.article_id, article.content)
        return self._client.complete(
            [
                {"role": "system", "content": "Answer support questions accurately."},
                {"role": "user", "content": prompt},
            ]
        )


LLM_ENV_VARS = (
    "SUPPORT_EVAL_LLM_BASE_URL",
    "SUPPORT_EVAL_LLM_API_KEY",
    "SUPPORT_EVAL_LLM_MODEL",
)


class OpenAICompatibleBackend(SupportAssistant):
    """Assistant backed by any OpenAI-compatible chat endpoint."""

    def __init__(
        self, retriever: PolicyRetriever, prompts: PromptCatalog, client: ChatClient
    ) -> None:
        super().__init__(retriever, LLMResponseGenerator(client), prompts, "openai-compatible")

    @classmethod
    def from_env(
        cls,
        retriever: PolicyRetriever,
        prompts: PromptCatalog,
        environ: Mapping[str, str] | None = None,
    ) -> OpenAICompatibleBackend:
        """Build the backend from environment variables listed in LLM_ENV_VARS."""
        env = os.environ if environ is None else environ
        missing = [key for key in LLM_ENV_VARS if not env.get(key)]
        if missing:
            raise ValueError(f"Missing environment variables for the LLM backend: {missing}")
        client = HttpChatClient(
            base_url=env["SUPPORT_EVAL_LLM_BASE_URL"],
            api_key=env["SUPPORT_EVAL_LLM_API_KEY"],
            model=env["SUPPORT_EVAL_LLM_MODEL"],
        )
        return cls(retriever, prompts, client)
