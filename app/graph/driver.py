"""Neo4j driver singletons.

Two drivers, not one: the MCP server connects with read-only credentials so that
LLM-generated Cypher cannot write even if the guard in ``app/mcp/guards.py`` is
ever bypassed. Locally both may resolve to the same account; in a real deployment
they should not.
"""

import logging
from contextlib import contextmanager

from neo4j import GraphDatabase

from config import (
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_READONLY_PASSWORD,
    NEO4J_READONLY_USER,
    NEO4J_URI,
    NEO4J_USER,
)

logger = logging.getLogger(__name__)

_drivers: dict[str, object] = {}


def get_driver(read_only: bool = False):
    key = "ro" if read_only else "rw"
    if key not in _drivers:
        user = NEO4J_READONLY_USER if read_only else NEO4J_USER
        password = NEO4J_READONLY_PASSWORD if read_only else NEO4J_PASSWORD
        _drivers[key] = GraphDatabase.driver(NEO4J_URI, auth=(user, password))
        logger.info("Opened Neo4j driver (%s) to %s", key, NEO4J_URI)
    return _drivers[key]


@contextmanager
def session(read_only: bool = False):
    driver = get_driver(read_only=read_only)
    with driver.session(database=NEO4J_DATABASE) as s:
        yield s


def run_read(query: str, params: dict | None = None, read_only: bool = False) -> list[dict]:
    """Execute a read query inside a read transaction and materialise the rows.

    Parameters are passed as a mapping rather than keyword arguments: the
    full-text search takes a parameter named ``query``, which as a keyword
    collides with the driver's own positional ``query`` argument.
    """
    with session(read_only=read_only) as s:
        return s.execute_read(lambda tx: [record.data() for record in tx.run(query, params or {})])


def close_drivers() -> None:
    for driver in _drivers.values():
        driver.close()
    _drivers.clear()
