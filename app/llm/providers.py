"""LLM and embedding provider factories.

The stack is provider-agnostic: chat and embedding models are selected through
environment variables, so the same code runs on OpenAI, Anthropic or Google
without changes.
"""

from config import (
    ANTHROPIC_API_KEY,
    CRITIC_MODEL,
    EMBEDDING_MODEL,
    GOOGLE_API_KEY,
    LLM_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
)

DEFAULT_CHAT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-5",
    "google": "gemini-2.0-flash",
}

DEFAULT_EMBEDDING_MODELS = {
    "openai": "text-embedding-3-small",
    "google": "models/text-embedding-004",
}

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "models/text-embedding-004": 768,
}


def get_chat_model(temperature: float = 0.0, model: str | None = None):
    """Return a LangChain chat model for the configured provider."""
    model = model or LLM_MODEL or DEFAULT_CHAT_MODELS.get(LLM_PROVIDER)

    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, api_key=OPENAI_API_KEY)

    if LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, api_key=ANTHROPIC_API_KEY)

    if LLM_PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=GOOGLE_API_KEY)

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {LLM_PROVIDER!r}. Expected one of {sorted(DEFAULT_CHAT_MODELS)}."
    )


def get_critic_model():
    """Chat model for the critic service.

    The critic runs at a higher temperature on a deliberately different model when
    CRITIC_MODEL is set: an independent verifier that shares the author's model and
    settings tends to agree with it.
    """
    return get_chat_model(temperature=0.3, model=CRITIC_MODEL or None)


def get_embeddings():
    """Return a LangChain embedding model.

    Anthropic does not serve embeddings, so an Anthropic chat setup falls back to
    OpenAI embeddings and requires OPENAI_API_KEY to be present as well.
    """
    provider = "openai" if LLM_PROVIDER == "anthropic" else LLM_PROVIDER
    model = EMBEDDING_MODEL or DEFAULT_EMBEDDING_MODELS.get(provider)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model, api_key=OPENAI_API_KEY)

    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=GOOGLE_API_KEY)

    raise ValueError(
        f"Unsupported embedding provider: {provider!r}. Expected one of {sorted(DEFAULT_EMBEDDING_MODELS)}."
    )


def active_embedding_model() -> str:
    """Name of the embedding model in use, as written into the dump manifest."""
    provider = "openai" if LLM_PROVIDER == "anthropic" else LLM_PROVIDER
    return EMBEDDING_MODEL or DEFAULT_EMBEDDING_MODELS.get(provider, "")
