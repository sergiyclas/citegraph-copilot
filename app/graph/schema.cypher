// Citation knowledge graph schema.
// Applied by scripts/load_dump.py on startup; every statement is idempotent.
//
// Embeddings are stored as LIST<FLOAT>, not as the native VECTOR type. The
// native type requires the block store format, which is not available in
// Community edition ("No supported database format 'block'. Available formats
// are: 'standard', 'aligned'."). The vector index works the same either way.

CREATE CONSTRAINT paper_id   IF NOT EXISTS FOR (p:Paper)    REQUIRE p.arxiv_id   IS UNIQUE;
CREATE CONSTRAINT author_id  IF NOT EXISTS FOR (a:Author)   REQUIRE a.author_key IS UNIQUE;
CREATE CONSTRAINT method_key IF NOT EXISTS FOR (m:Method)   REQUIRE m.name       IS UNIQUE;
CREATE CONSTRAINT cat_code   IF NOT EXISTS FOR (c:Category) REQUIRE c.code       IS UNIQUE;

CREATE INDEX paper_published IF NOT EXISTS FOR (p:Paper) ON (p.published);
CREATE INDEX paper_cited     IF NOT EXISTS FOR (p:Paper) ON (p.citation_count);

CREATE FULLTEXT INDEX paper_text IF NOT EXISTS
FOR (p:Paper) ON EACH [p.title, p.abstract];

// Filterable properties give pre-filtered ANN: the year and category filters run
// inside the HNSW traversal instead of discarding rows after top-k, so a narrow
// filter cannot come back empty just because the raw top-k held other papers.
CREATE VECTOR INDEX paper_embedding IF NOT EXISTS
FOR (p:Paper) ON p.embedding
WITH [p.published, p.primary_category]
OPTIONS { indexConfig: {
  `vector.dimensions`: $dim,
  `vector.similarity_function`: 'cosine',
  `vector.hnsw.m`: 16,
  `vector.hnsw.ef_construction`: 100
}};

CREATE VECTOR INDEX method_embedding IF NOT EXISTS
FOR (m:Method) ON m.embedding
OPTIONS { indexConfig: {
  `vector.dimensions`: $dim,
  `vector.similarity_function`: 'cosine'
}};
