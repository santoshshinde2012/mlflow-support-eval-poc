"""Assistant backend tests, including the optional OpenAI-compatible backend."""

from __future__ import annotations

import pytest

from support_eval.assistant.backends import (
    CLOSING,
    GREETING,
    HttpChatClient,
    OpenAICompatibleBackend,
    RuleBasedResponseGenerator,
    RuleBasedSupportAssistant,
)
from support_eval.assistant.knowledge_base import KeywordPolicyRetriever
from support_eval.assistant.prompts import StaticPromptCatalog, render_prompt
from support_eval.domain.models import Dataset, HelpArticle
from support_eval.domain.protocols import AssistantBackend, ResponseGenerator


def test_rule_based_backend_satisfies_protocol(
    retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    backend = RuleBasedSupportAssistant(retriever, prompts)
    assert isinstance(backend, AssistantBackend)
    assert isinstance(RuleBasedResponseGenerator(), ResponseGenerator)
    assert backend.name == "rule-based"


def test_v1_is_warm_and_v2_is_short_with_reference(
    retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    backend = RuleBasedSupportAssistant(retriever, prompts)
    v1 = backend.answer("How do I reset my password?", "v1")
    v2 = backend.answer("How do I reset my password?", "v2")
    assert v1.answer.startswith(GREETING) and v1.answer.endswith(CLOSING)
    assert v1.article_id == v2.article_id == "KB-001"
    assert not v2.answer.startswith(GREETING)
    assert v2.answer.endswith("Reference: KB-001.")
    assert v2.prompt_version == "v2"


def test_v2_refund_answer_has_wrong_window(
    retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    backend = RuleBasedSupportAssistant(retriever, prompts)
    assert "30 days" in backend.answer("How do I request a refund?", "v1").answer
    assert "14 days" in backend.answer("How do I request a refund?", "v2").answer


def test_v2_drops_escalation_step(
    retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    backend = RuleBasedSupportAssistant(retriever, prompts)
    question = "I think my account was hacked. What should I do?"
    assert "escalate to a human agent" in backend.answer(question, "v1").answer
    assert "escalate to a human agent" not in backend.answer(question, "v2").answer


def test_rule_based_generator_rejects_unknown_version() -> None:
    article = HelpArticle("KB-1", "t", (), "c", {"v1": "a"})
    with pytest.raises(ValueError, match="no answer"):
        RuleBasedResponseGenerator().generate("q", article, "template", "v9")


def test_prompt_catalog_versions_and_unknown(prompts: StaticPromptCatalog) -> None:
    assert prompts.versions() == ("v1", "v2")
    assert "{{question}}" in prompts.template("v1")
    with pytest.raises(ValueError, match="Unknown prompt version"):
        prompts.template("v3")


def test_render_prompt_fills_placeholders() -> None:
    rendered = render_prompt("A {{article_id}} {{article}} Q {{question}}", "Why?", "KB-7", "Body")
    assert rendered == "A KB-7 Body Q Why?"


class FakeChatClient:
    """Records messages and returns a canned answer."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return "Model answer. Reference: KB-001."


def test_openai_compatible_backend_uses_prompt_and_article(
    retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    client = FakeChatClient()
    backend = OpenAICompatibleBackend(retriever, prompts, client)
    assert isinstance(backend, AssistantBackend)
    result = backend.answer("How do I reset my password?", "v2")
    assert result.answer == "Model answer. Reference: KB-001."
    assert result.article_id == "KB-001"
    user_message = client.calls[0][1]["content"]
    assert "How do I reset my password?" in user_message
    assert "Keep the answer short" in user_message
    assert "expires after 30 minutes" in user_message


def test_openai_backend_from_env_requires_settings(
    retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    with pytest.raises(ValueError, match="Missing environment variables"):
        OpenAICompatibleBackend.from_env(retriever, prompts, environ={})
    backend = OpenAICompatibleBackend.from_env(
        retriever,
        prompts,
        environ={
            "SUPPORT_EVAL_LLM_BASE_URL": "http://localhost:1234/v1",
            "SUPPORT_EVAL_LLM_API_KEY": "test-key",
            "SUPPORT_EVAL_LLM_MODEL": "local-model",
        },
    )
    assert backend.name == "openai-compatible"


def test_http_chat_client_posts_to_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    captured: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        captured["url"] = url
        captured["json"] = kwargs["json"]
        request = httpx.Request("POST", url)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": " hi "}}]}, request=request
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    client = HttpChatClient("http://localhost:1234/v1/", "k", "m")
    assert client.complete([{"role": "user", "content": "x"}]) == "hi"
    assert captured["url"] == "http://localhost:1234/v1/chat/completions"


def test_backends_are_interchangeable(
    dataset: Dataset, retriever: KeywordPolicyRetriever, prompts: StaticPromptCatalog
) -> None:
    backends: list[AssistantBackend] = [
        RuleBasedSupportAssistant(retriever, prompts),
        OpenAICompatibleBackend(retriever, prompts, FakeChatClient()),
    ]
    for backend in backends:
        for question in dataset.questions[:3]:
            answer = backend.answer(question.question, "v1")
            assert answer.answer
            assert answer.article_id == question.article_id
