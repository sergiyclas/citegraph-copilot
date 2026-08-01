"""The example environment file must be safe to copy verbatim.

python-dotenv does not strip an inline comment that follows an empty value, so

    LLM_MODEL=       # blank means provider default

parses as the literal string "# blank means provider default". Every request
then asks for a model named after the comment and the API answers "invalid model
ID", which points nowhere near the actual cause.
"""

from pathlib import Path

from dotenv import dotenv_values

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"

# Values that are meant to be filled in by the user and left blank by default.
EXPECTED_BLANK = {
    "LLM_MODEL",
    "EMBEDDING_MODEL",
    "CRITIC_MODEL",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "NEO4J_READONLY_USER",
    "NEO4J_READONLY_PASSWORD",
    "SEMANTIC_SCHOLAR_API_KEY",
}


def test_no_value_is_a_comment():
    values = dotenv_values(ENV_EXAMPLE)
    for key, value in values.items():
        assert not (value or "").lstrip().startswith("#"), (
            f"{key} parses as a comment. Move the comment to its own line."
        )


def test_placeholders_parse_as_empty():
    values = dotenv_values(ENV_EXAMPLE)
    for key in EXPECTED_BLANK:
        assert key in values, f"{key} is missing from .env.example"
        assert not values[key], f"{key} should be blank, got {values[key]!r}"


def test_example_covers_every_setting_config_reads():
    """A setting config reads but the example never mentions is undiscoverable."""
    import config

    documented = set(dotenv_values(ENV_EXAMPLE))
    source = Path(config.__file__).read_text(encoding="utf-8")

    referenced = set(__import__("re").findall(r'os\.getenv\(\s*"([A-Z0-9_]+)"', source))
    # Paths have sensible defaults derived from BASE_DIR and are not worth documenting.
    internal = {"GRAPH_DUMP_DIR", "RUNTIME_DIR", "CACHE_DIR", "CHECKPOINT_PATH",
                "NEO4J_DATABASE", "HOST", "MCP_URL", "GRAPH_ANALYST_URL",
                "LITERATURE_SCOUT_URL", "CRITIC_URL", "MAX_REVISIONS"}

    missing = referenced - documented - internal
    assert not missing, f".env.example does not mention: {sorted(missing)}"


def test_blank_readonly_credentials_fall_back_to_the_main_account(monkeypatch):
    """An empty variable is "", not the getenv default.

    .env.example ships NEO4J_READONLY_USER blank and documents that it reuses
    NEO4J_USER. Reading it with a getenv default silently produces an empty
    username, which the driver rejects as an invalid auth token.
    """
    import importlib

    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "secret")
    monkeypatch.setenv("NEO4J_READONLY_USER", "")
    monkeypatch.setenv("NEO4J_READONLY_PASSWORD", "")

    import config

    reloaded = importlib.reload(config)
    assert reloaded.NEO4J_READONLY_USER == "neo4j"
    assert reloaded.NEO4J_READONLY_PASSWORD == "secret"

    importlib.reload(config)
