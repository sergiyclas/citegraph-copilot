import pytest

from app.llm import providers


def test_default_chat_models_cover_supported_providers():
    assert set(providers.DEFAULT_CHAT_MODELS) == {"openai", "anthropic", "google"}


def test_unknown_provider_raises(monkeypatch):
    monkeypatch.setattr(providers, "LLM_PROVIDER", "cohere")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        providers.get_chat_model()


def test_anthropic_falls_back_to_openai_embeddings(monkeypatch):
    """Anthropic serves no embedding endpoint, so embeddings must fall back."""
    monkeypatch.setattr(providers, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(providers, "EMBEDDING_MODEL", "")

    captured = {}

    class FakeEmbeddings:
        def __init__(self, model, api_key):
            captured["model"] = model

    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", FakeEmbeddings, raising=False)

    providers.get_embeddings()

    assert captured["model"] == providers.DEFAULT_EMBEDDING_MODELS["openai"]


def test_active_embedding_model_matches_manifest_dimension(monkeypatch):
    """Every default embedding model must have a known dimension.

    The dump manifest records both; a model without a registered dimension would
    make the startup guard unable to detect a mismatch.
    """
    for provider, model in providers.DEFAULT_EMBEDDING_MODELS.items():
        monkeypatch.setattr(providers, "LLM_PROVIDER", provider)
        monkeypatch.setattr(providers, "EMBEDDING_MODEL", "")
        assert providers.active_embedding_model() == model
        assert model in providers.EMBEDDING_DIMENSIONS


def test_critic_uses_its_own_model_when_configured(monkeypatch):
    """The critic must be able to run on a different model than the author."""
    monkeypatch.setattr(providers, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(providers, "CRITIC_MODEL", "gpt-4o")

    captured = {}

    class FakeChat:
        def __init__(self, model, temperature, api_key):
            captured["model"] = model
            captured["temperature"] = temperature

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChat, raising=False)

    providers.get_critic_model()

    assert captured["model"] == "gpt-4o"
    assert captured["temperature"] > 0
