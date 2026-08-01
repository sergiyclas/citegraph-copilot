"""Single source of configuration.

Every module reads settings from here, never from ``os.environ`` directly, so the
whole stack can be reconfigured through one ``.env`` file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
GRAPH_DUMP_DIR = Path(os.getenv("GRAPH_DUMP_DIR", BASE_DIR / "data" / "graph"))
RUNTIME_DIR = Path(os.getenv("RUNTIME_DIR", BASE_DIR / "app" / "data"))
STATIC_DIR = BASE_DIR / "static"
CACHE_DIR = Path(os.getenv("CACHE_DIR", BASE_DIR / "data" / ".cache"))

# LLM providers
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip()
CRITIC_MODEL = os.getenv("CRITIC_MODEL", "").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "citegraph")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")
# Separate read-only credentials for the MCP server: a real privilege boundary,
# not just an application-level check.
#
# `or` rather than a getenv default: a variable that is present but empty (which
# is how .env.example ships it) returns "", not the default, and an empty
# username reaches the driver as an invalid auth token.
NEO4J_READONLY_USER = os.getenv("NEO4J_READONLY_USER") or NEO4J_USER
NEO4J_READONLY_PASSWORD = os.getenv("NEO4J_READONLY_PASSWORD") or NEO4J_PASSWORD

# Ports
API_PORT = int(os.getenv("API_PORT", "8070"))
MCP_PORT = int(os.getenv("MCP_PORT", "8931"))
GRAPH_ANALYST_PORT = int(os.getenv("GRAPH_ANALYST_PORT", "9101"))
LITERATURE_SCOUT_PORT = int(os.getenv("LITERATURE_SCOUT_PORT", "9102"))
CRITIC_PORT = int(os.getenv("CRITIC_PORT", "9103"))
HOST = os.getenv("HOST", "0.0.0.0")

# Service URLs used by the orchestrator to reach the A2A agents.
MCP_URL = os.getenv("MCP_URL", f"http://localhost:{MCP_PORT}/mcp")
GRAPH_ANALYST_URL = os.getenv("GRAPH_ANALYST_URL", f"http://localhost:{GRAPH_ANALYST_PORT}")
LITERATURE_SCOUT_URL = os.getenv("LITERATURE_SCOUT_URL", f"http://localhost:{LITERATURE_SCOUT_PORT}")
CRITIC_URL = os.getenv("CRITIC_URL", f"http://localhost:{CRITIC_PORT}")

# Orchestration
COVERAGE_THRESHOLD = float(os.getenv("COVERAGE_THRESHOLD", "0.7"))
MAX_INGEST_ROUNDS = int(os.getenv("MAX_INGEST_ROUNDS", "2"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))
CHECKPOINT_BACKEND = os.getenv("CHECKPOINT_BACKEND", "memory").lower()
CHECKPOINT_PATH = Path(os.getenv("CHECKPOINT_PATH", RUNTIME_DIR / "checkpoints.sqlite"))

# Dump building (scripts/, never needed at runtime)
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
TARGET_PAPER_COUNT = int(os.getenv("TARGET_PAPER_COUNT", "800"))


def has_llm_key() -> bool:
    """Whether the stack can run in Full mode, or only in Graph-only mode.

    Graph-only is a documented, fully usable mode: every structural primitive
    (lineage, shortest path, neighbourhood) is plain Cypher and needs no embeddings.
    """
    return bool({"openai": OPENAI_API_KEY, "anthropic": ANTHROPIC_API_KEY, "google": GOOGLE_API_KEY}.get(LLM_PROVIDER))
