"""Query builders must parameterise every user value.

String-formatting a user value into Cypher is the injection path that the
read-only guard cannot catch, because the resulting query is syntactically a
normal read. These tests assert the value never appears in the query text.
"""

import pytest

from app.graph import queries

INJECTION = "x' DETACH DELETE n //"


def _all_builders_with_user_values():
    return [
        ("paper_by_id", queries.paper_by_id(INJECTION)),
        ("search_papers_fulltext", queries.search_papers_fulltext(INJECTION, top_k=5)),
        ("citation_neighborhood", queries.citation_neighborhood(INJECTION)),
        ("citation_lineage", queries.citation_lineage([INJECTION])),
        ("shortest_citation_path", queries.shortest_citation_path(INJECTION, INJECTION)),
        ("compare_methods", queries.compare_methods(INJECTION, INJECTION)),
        ("evidence_subgraph", queries.evidence_subgraph([INJECTION])),
        ("subgraph_edges", queries.subgraph_edges([INJECTION])),
    ]


@pytest.mark.parametrize("name,built", _all_builders_with_user_values())
def test_user_values_never_reach_the_query_text(name, built):
    query, params = built
    assert INJECTION not in query, f"{name} interpolated a user value into Cypher"
    assert "$" in query, f"{name} produced a query with no parameters"
    assert INJECTION in str(params.values()), f"{name} dropped the user value from params"


@pytest.mark.parametrize("name,built", _all_builders_with_user_values())
def test_builders_return_query_and_params(name, built):
    query, params = built
    assert isinstance(query, str) and query.strip()
    assert isinstance(params, dict)


def test_direction_is_validated_not_interpolated():
    """Direction picks a fixed pattern; an unknown value must not reach Cypher."""
    with pytest.raises(ValueError, match="Unsupported direction"):
        queries.citation_neighborhood("1706.03762", direction="both; DROP INDEX x")
    with pytest.raises(ValueError, match="Unsupported direction"):
        queries.citation_lineage(["1706.03762"], direction="sideways")


def test_hop_counts_are_bounded():
    """Hop counts are inlined into the pattern, so they must be validated."""
    with pytest.raises(ValueError, match="hops must be between"):
        queries.citation_neighborhood("1706.03762", hops=99)
    with pytest.raises(ValueError, match="max_hops must be between"):
        queries.citation_lineage(["1706.03762"], max_hops=0)
    with pytest.raises(ValueError, match="max_hops must be between"):
        queries.shortest_citation_path("a", "b", max_hops=50)
    with pytest.raises(ValueError, match="hops must be between"):
        queries.evidence_subgraph(["a"], hops=7)


def test_vector_search_filters_inside_the_index_scan():
    """Filters must sit inside the SEARCH clause, not in a WHERE after top-k.

    Post-filtering an unfiltered top-k is the bug this design avoids: asking for
    5 papers since 2024 would return nothing whenever the nearest 5 were older.
    """
    query, params = queries.search_papers_vector(top_k=5, year_from=2024, category="cs.CL")

    search_clause = query[query.index("SEARCH"):query.index("SCORE AS score")]
    assert "WHERE" in search_clause
    assert "$year_from" in search_clause
    assert "$category" in search_clause
    assert params["year_from"] == "2024-01-01"


def test_vector_search_without_filters_has_no_where():
    query, _ = queries.search_papers_vector(top_k=5)
    assert "WHERE" not in query


def test_vector_search_uses_search_clause_not_deprecated_procedure():
    """db.index.vector.queryNodes was deprecated in Neo4j 2026.04."""
    query, _ = queries.search_papers_vector(top_k=5)
    assert "db.index.vector.queryNodes" not in query
    assert "SEARCH" in query


def test_filters_are_parameterised_not_concatenated():
    query, params = queries.search_papers_fulltext("attention", year_from=2024, category="cs.CL")
    assert "2024" not in query
    assert "cs.CL" not in query
    assert params["year_from"] == 2024
    assert params["category"] == "cs.CL"
