
import os

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, ConfigDict, Field

from .retriever import RetrievedCode


MODEL_NAME = "openai/gpt-oss-20b"


class QueryRewriteResult(BaseModel):
    """Structured output containing an improved search query."""

    model_config = ConfigDict(extra="forbid")

    rewritten_query: str = Field(
        description=(
            "A concise repository search query that preserves "
            "the original developer question."
        )
    )


class CodeQueryRewriter:
    """
    Rewrites developer questions to improve code retrieval.

    The component does not retrieve code or generate answers.
    It only produces an improved search query.
    """

    def __init__(
        self,
        model: str = MODEL_NAME,
        client=None,
    ):
        self.model = model
        self.client = client

    def _get_client(self):
        """Initialize the Groq client only when rewriting is needed."""

        if self.client is not None:
            return self.client

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not found in the .env file."
            )

        self.client = Groq(api_key=api_key)

        return self.client

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        previous_queries: list[str],
        retrieved_code: list[RetrievedCode],
    ) -> str:
        """
        Generate a better search query based on previous attempts.
        """

        if (
            not isinstance(original_question, str)
            or not original_question.strip()
        ):
            raise ValueError(
                "Original question must be non-empty."
            )

        if (
            not isinstance(current_query, str)
            or not current_query.strip()
        ):
            raise ValueError(
                "Current query must be non-empty."
            )

        if not isinstance(previous_queries, list):
            raise ValueError(
                "Previous queries must be a list."
            )

        # Give the model limited feedback about previous results.
        evidence_summaries = []

        for item in retrieved_code[:3]:

            evidence_summaries.append(
                f"File: {item.source_path}\n"
                f"Symbol: {item.symbol or 'Module-level code'}\n"
                f"Language: {item.language}\n"
                f"Code excerpt:\n{item.content[:400]}"
            )

        evidence_context = (
            "\n\n".join(evidence_summaries)
            if evidence_summaries
            else "No code chunks were retrieved."
        )

        previous_query_text = (
            "\n".join(
                f"- {query}"
                for query in previous_queries
            )
            if previous_queries
            else "None"
        )

        system_prompt = """
You are a search-query improvement assistant
for a software repository investigation system.

Your job is to rewrite developer questions so that
semantic code retrieval has a better chance of finding
the relevant source code.

RULES:

1. Preserve the original developer's intent.
2. Do not answer the developer's question.
3. Do not invent repository files or functions.
4. Use useful programming terminology and synonyms.
5. Keep the rewritten query concise.
6. Do not simply repeat an earlier query.
7. Do not change the underlying meaning.

Return the result using the required JSON schema.
"""

        user_prompt = f"""
Original developer question:
{original_question}

Current search query:
{current_query}

Previously attempted queries:
{previous_query_text}

Summary of previously retrieved code:
{evidence_context}

Create one improved search query that preserves
the original developer's intent.
"""

        client = self._get_client()

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "query_rewrite",
                    "strict": True,
                    "schema": QueryRewriteResult.model_json_schema(),
                },
            },
        )

        generated_content = (
            response.choices[0].message.content
        )

        if not generated_content:
            raise RuntimeError(
                "Groq returned an empty query rewrite."
            )

        result = QueryRewriteResult.model_validate_json(
            generated_content
        )

        rewritten_query = result.rewritten_query.strip()

        if not rewritten_query:
            raise ValueError(
                "The rewritten query cannot be empty."
            )

        if len(rewritten_query) > 300:
            raise ValueError(
                "The rewritten query is too long."
            )

        return rewritten_query
