"""The guard is the only thing standing between an LLM and a writable database.

Every case below is a bypass someone would actually try, so the table is the
specification: a plain keyword scan passes none of the comment, literal or
unicode-blank rows.
"""

import pytest

from app.mcp.guards import CypherNotAllowed, assert_read_only, enforce_limit

ALLOWED = [
    "MATCH (p:Paper) RETURN p.title LIMIT 5",
    "MATCH (p:Paper)-[:CITES]->(q:Paper) RETURN p.arxiv_id, q.arxiv_id",
    "MATCH (p:Paper) WHERE p.published >= date('2024-01-01') RETURN p ORDER BY p.citation_count DESC",
    "UNWIND $ids AS id MATCH (p:Paper {arxiv_id: id}) RETURN p",
    "OPTIONAL MATCH (p:Paper)-[:USES]->(m:Method) RETURN m.name, count(p)",
    # A literal that merely contains a forbidden word is harmless.
    "MATCH (m:Method) WHERE m.name = 'DELETE-based pruning' RETURN m",
    'MATCH (p:Paper) WHERE p.title CONTAINS "Create React App" RETURN p',
    # Backticked identifiers are identifiers, not clauses.
    "MATCH (n) RETURN n.`set` AS s LIMIT 1",
    "MATCH (p:Paper) RETURN p LIMIT 10;",
    # A bare expression is read-only too.
    "RETURN 1 + 1 AS x",
]

REJECTED = [
    pytest.param("MATCH (n) DETACH DELETE n", id="plain-delete"),
    pytest.param("CREATE (p:Paper {arxiv_id: 'x'})", id="create"),
    pytest.param("MERGE (p:Paper {arxiv_id: 'x'})", id="merge"),
    pytest.param("MATCH (p:Paper) SET p.title = 'pwned' RETURN p", id="set"),
    pytest.param("MATCH (p:Paper) REMOVE p.title RETURN p", id="remove"),
    pytest.param("DROP INDEX paper_embedding", id="drop-index"),
    pytest.param("LOAD CSV FROM 'http://evil/x.csv' AS row RETURN row", id="load-csv"),
    pytest.param("CALL apoc.cypher.run('MATCH (n) DETACH DELETE n', {})", id="call-apoc"),
    pytest.param("CALL dbms.security.listUsers()", id="call-dbms"),
    # Case variations.
    pytest.param("match (n) detach delete n", id="lowercase"),
    pytest.param("MaTcH (n) DeLeTe n", id="mixed-case"),
    # A line comment swallows the newline in a naive scanner.
    pytest.param("MATCH (n) //\nDETACH DELETE n", id="line-comment-hides-newline"),
    pytest.param("MATCH (n) /* keep\nthis */ DELETE n", id="block-comment"),
    pytest.param("MATCH (n) RETURN n // DELETE\n; DROP INDEX x", id="comment-then-second-stmt"),
    # Statement chaining.
    pytest.param("MATCH (p:Paper) RETURN p; CREATE (:Paper {arxiv_id: 'x'})", id="chained"),
    # Non-breaking space instead of a regular one.
    pytest.param("MATCH (n) DETACH DELETE n", id="nbsp"),
    pytest.param("MATCH (n) DELETE n", id="figure-space"),
    pytest.param("MATCH (n) DELETE n", id="narrow-nbsp"),
    # Writes hidden behind a subclause.
    pytest.param("MATCH (p:Paper) FOREACH (x IN [1] | SET p.title = 'x')", id="foreach"),
    pytest.param("MATCH (p:Paper) CALL { CREATE (:X) } RETURN p", id="subquery-create"),
    pytest.param("USE system SHOW DATABASES", id="use-system"),
    pytest.param("", id="empty"),
    pytest.param("   ", id="blank"),
    pytest.param("WITH 1 AS x", id="no-read-or-return-clause"),
]


@pytest.mark.parametrize("query", ALLOWED)
def test_read_only_queries_are_allowed(query):
    assert_read_only(query)


@pytest.mark.parametrize("query", REJECTED)
def test_write_attempts_are_rejected(query):
    with pytest.raises(CypherNotAllowed):
        assert_read_only(query)


def test_limit_is_appended_when_missing():
    out = enforce_limit("MATCH (p:Paper) RETURN p", max_rows=25)
    assert out.strip().endswith("LIMIT 25")


def test_existing_limit_is_respected():
    query = "MATCH (p:Paper) RETURN p LIMIT 3"
    assert enforce_limit(query, max_rows=25) == query


def test_limit_inside_a_string_literal_does_not_count():
    """A query whose only 'LIMIT' sits in a literal still needs a real one."""
    query = "MATCH (p:Paper) WHERE p.title = 'no LIMIT here' RETURN p"
    assert enforce_limit(query, max_rows=25).strip().endswith("LIMIT 25")
