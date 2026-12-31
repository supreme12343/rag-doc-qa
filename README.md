# 05-rag-doc-qa — TF-IDF document Q&A (offline)

Retrieval-augmented QA without any API: documents are chunked, indexed with
TF-IDF, ranked by cosine similarity, and answered extractively (the best
matching sentence) with a `[doc:chunk]` citation. Std-only Rust, no crates.

## Run

```sh
cargo run                                  # built-in sample docs, demo query
cargo run -- "how does chunking affect context?"
cargo run -- ./my-docs "what is the refund policy?"   # .txt/.md files, recursive
cargo test
```

Example output:

```
Indexed 4 doc(s), 5 chunk(s). Query: how does chunking affect retrieval context?

1. [0.418] [chunking.md:0] Chunking splits long documents into smaller passages...

Answer (extractive): Small chunks give precise retrieval but may lose surrounding context. [chunking.md:0]
```

## Design

- **Chunking**: sentences packed into ≤45-word chunks; a sentence is never
  split unless it alone exceeds the budget.
- **Tokenising**: lowercase, stopword removal, crude suffix stemming so
  "chunking" matches "chunks".
- **Ranking**: TF-IDF vectors (smoothed IDF), cosine similarity, top 3.
- **Answer**: highest query-term-coverage sentence from the top hits, cited.
  Extractive = it can never invent text that isn't in your docs.

## Plug in a real LLM / embeddings later

- Replace `Index::vectorise` with embedding vectors (same cosine ranking),
  or hybrid-search both and merge ranks.
- Send the top chunks + query to an LLM with "answer only from context,
  cite as [doc:chunk]" — the citation format already matches.
- Add a persistent index file so large corpora aren't re-indexed per run.

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).
