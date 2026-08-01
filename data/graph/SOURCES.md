# Data sources

## Paper metadata and abstracts

arXiv API (`https://export.arxiv.org/api/query`).

arXiv metadata is released under **CC0 1.0 Universal** (public domain dedication),
which is why the abstracts in `papers.jsonl.gz` can be committed to this
repository without further conditions.

- https://info.arxiv.org/help/api/index.html
- https://info.arxiv.org/help/license/index.html

Thank you to arXiv for use of its open access interoperability.

## Citation edges

Semantic Scholar Academic Graph API (`https://api.semanticscholar.org/graph/v1`),
licensed **ODC-BY 1.0**.

Only identifier pairs are taken from this source: `edges.csv.gz` records which
arXiv id cites which. No Semantic Scholar text is redistributed.

- https://www.semanticscholar.org/product/api
- https://opendatacommons.org/licenses/by/1-0/

## Method entities

`methods.json` is derived: method names were extracted from the CC0 abstracts by
an LLM, then normalised and filtered to those mentioned by at least two papers.
It is a derived annotation of public-domain text, not third-party data.
