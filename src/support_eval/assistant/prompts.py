"""Prompt templates for the two assistant versions under comparison."""

from __future__ import annotations

from collections.abc import Mapping

BASELINE_VERSION = "v1"
CANDIDATE_VERSION = "v2"

PROMPT_TEMPLATES: Mapping[str, str] = {
    BASELINE_VERSION: (
        "You are a friendly customer support assistant for an online shop.\n"
        "Answer the customer's question using only the help article below.\n"
        "Be warm and thorough: greet the customer, explain each step, and close by "
        "offering more help.\n"
        "Use the policy exactly as written in the article. If the article says to "
        "escalate to a human agent, include that step.\n\n"
        "Help article ({{article_id}}): {{article}}\n\n"
        "Customer question: {{question}}\n"
        "Answer:"
    ),
    CANDIDATE_VERSION: (
        "You are a concise customer support assistant for an online shop.\n"
        "Answer the customer's question using only the help article below.\n"
        "Keep the answer short and direct: no greeting and no closing offer.\n"
        "Use the policy exactly as written in the article. If the article says to "
        "escalate to a human agent, include that step.\n"
        "End with a reference to the help article id.\n\n"
        "Help article ({{article_id}}): {{article}}\n\n"
        "Customer question: {{question}}\n"
        "Answer:"
    ),
}


class StaticPromptCatalog:
    """Serves the built-in prompt templates."""

    def __init__(self, templates: Mapping[str, str] | None = None) -> None:
        self._templates = dict(templates or PROMPT_TEMPLATES)

    def versions(self) -> tuple[str, ...]:
        """Return version labels, baseline first."""
        return tuple(self._templates)

    def template(self, version: str) -> str:
        """Return the template for a version."""
        try:
            return self._templates[version]
        except KeyError as exc:
            raise ValueError(f"Unknown prompt version: {version}") from exc


def render_prompt(template: str, question: str, article_id: str, article: str) -> str:
    """Fill the prompt placeholders with the question and the help article."""
    return (
        template.replace("{{article_id}}", article_id)
        .replace("{{article}}", article)
        .replace("{{question}}", question)
    )
