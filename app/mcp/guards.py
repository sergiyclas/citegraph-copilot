"""Read-only guard for LLM-generated Cypher.

This is the second of two layers. The first is a Neo4j account that simply has no
write privileges: that is the real boundary. This parser exists so a rejected
query fails fast with a clear message instead of a driver-level error, and so the
rule is testable without a database.

The order of operations matters. Comments and string literals are stripped before
any keyword matching, otherwise every check is trivially bypassed:

    MATCH (n) //
    DETACH DELETE n
"""

import re

__all__ = ["CypherNotAllowed", "assert_read_only", "enforce_limit", "normalise"]


class CypherNotAllowed(ValueError):
    """Raised when a query is not provably read-only."""


# Clause keywords that write, alter or bypass the schema. Matched as whole words
# on the sanitised query.
FORBIDDEN_KEYWORDS = (
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "FOREACH",
    "LOAD",
    "CALL",
    "USE",
    "GRANT",
    "REVOKE",
    "START",
    "TERMINATE",
    "ALTER",
    "RENAME",
    "ENABLE",
    "DISABLE",
)

# Unicode blanks that look like a space but are not \s in some engines.
_UNICODE_BLANKS = dict.fromkeys(
    "             "
    "\u200b  ⁠　﻿",
    " ",
)

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT = re.compile(r"//[^\n]*")
_SINGLE_QUOTED = re.compile(r"'(?:\\.|[^'\\])*'", re.DOTALL)
_DOUBLE_QUOTED = re.compile(r'"(?:\\.|[^"\\])*"', re.DOTALL)
_BACKTICKED = re.compile(r"`(?:[^`]|``)*`", re.DOTALL)


def normalise(query: str) -> str:
    """Strip comments, literals and quoted identifiers, and fold blanks.

    The result is meant only for keyword inspection, never for execution.
    """
    text = query.translate(str.maketrans(_UNICODE_BLANKS))
    text = _BLOCK_COMMENT.sub(" ", text)
    text = _LINE_COMMENT.sub(" ", text)
    # Literals and backticked identifiers may legitimately contain the word
    # DELETE; blank them so they neither trigger nor hide a match.
    text = _SINGLE_QUOTED.sub("''", text)
    text = _DOUBLE_QUOTED.sub('""', text)
    text = _BACKTICKED.sub("``", text)
    return text


def assert_read_only(query: str) -> None:
    """Raise CypherNotAllowed unless the query is provably read-only."""
    if not query or not query.strip():
        raise CypherNotAllowed("Empty query.")

    sanitised = normalise(query)

    # Anything after a statement separator is a second statement. A trailing
    # semicolon is fine.
    if ";" in sanitised.rstrip().rstrip(";"):
        raise CypherNotAllowed("Multiple statements are not allowed; send one read query.")

    upper = sanitised.upper()
    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"(?<![A-Z0-9_]){keyword}(?![A-Z0-9_])", upper):
            raise CypherNotAllowed(
                f"{keyword} is not allowed. This endpoint accepts read-only queries "
                f"(MATCH / OPTIONAL MATCH / WITH / WHERE / RETURN / ORDER BY / LIMIT)."
            )

    if not re.search(r"(?<![A-Z0-9_])(MATCH|RETURN|UNWIND|SHOW)(?![A-Z0-9_])", upper):
        raise CypherNotAllowed("Query must read something: expected MATCH, UNWIND or RETURN.")


def enforce_limit(query: str, max_rows: int) -> str:
    """Append a LIMIT when the query has none, so no query can return the graph."""
    if re.search(r"(?<![A-Z0-9_])LIMIT(?![A-Z0-9_])", normalise(query).upper()):
        return query
    return f"{query.rstrip().rstrip(';')}\nLIMIT {max_rows}"
