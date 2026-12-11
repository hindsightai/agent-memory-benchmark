# AI-Memory-Book retrieval

[AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book) is a local, source-addressed SQLite FTS5 archive. The providers use CPU lexical search. They need no embedding, answer or judge service. Each run creates private SQLite files, an ID map and raw retrieval logs under its own `_store`. Keep these files local. The three published-format result files use the ordinary AMB context and scoring fields. The selected v2 LegalBench row is added alongside the retained v1 row and the unchanged identity result.

## Reproduction

This evaluation uses AMB base `d0c47a0b5d84e06ffe4df0ebba1bee13d04c04b1` plus this provider registration. Use Python 3.12, SQLite with FTS5, a C compiler, and the pinned core below. From the AMB checkout run

```bash
git clone --filter=blob:none --sparse https://github.com/Afloat16/AI-Memory-Book ../ai-memory-book-core
git -C ../ai-memory-book-core sparse-checkout set src
git -C ../ai-memory-book-core checkout --detach 856775d4e0d7fde81fb7ccc922b9922dff2cdd7f
uv sync --frozen
CC=gcc MEMORY_BOOK_BUILD_NATIVE=1 uv pip install --no-deps -e ../ai-memory-book-core
export MEMORY_BOOK_TEXT_BACKEND=native
unset AMB_LEGALBENCH_NAMES AMB_PMB_RETURN_CAP
uv run --no-sync python -m unittest discover -s tests -p 'test_ai_memory_book*.py'
uv run --no-sync amb run --dataset precisionmembench --split single-turn --memory ai-memory-book-identity --name ai-memory-book-identity
uv run --no-sync amb run --dataset legalbench-rag --split mini --memory ai-memory-book-sections-v2 --name ai-memory-book-sections-v2
```

The measured environment installed only the imports needed for these tracks, with versions constrained by the same lock. Unused Mem0 and Qdrant model imports were deferred locally. This PR leaves those providers untouched. Core and provider imports are lazy. AMB loaders, runner, modes and scorers were unchanged. The first tokenizer invocation can fetch the cl100k_base vocabulary. Download the complete dataset before offline replay.

## Configurations and limitations

- `ai-memory-book` uses native recall with 2,400 characters. It isolates users and keeps the first hit per document. It ignores metadata and has no tag support.
- `ai-memory-book-tagged` applies the caller's tag conditions to that prefix without backfill. It infers subjects and lifecycle labels from short notes. Only name tags allow approximate matching.
- `ai-memory-book-subject` adds aliases inferred from short leading headings. It can mistake descriptive words for names and miss relevant notes. On the 77 single-turn cases it passed 59, including 26/43 active cases. Precision was 0.7273 and recall 0.7220. The unfiltered baseline passed 17, with higher recall of 0.9468. This is the AMB port, independent of Tenure's separate evaluation.
- `ai-memory-book-knowledge` returns ranked original page spans with a token cap. It permits multiple hits per document. Character recall@5 was 0.214245 on the mini split.
- `ai-memory-book-routed` targets questions about a named document. FTS5 ranks documents using capitalized terms and numbers, falling back to all terms. It weights the opening 4,096 characters. Native recall then ranks pages in one document, and the adapter returns exact source windows under the shared token budget. It cannot combine multiple works in one response. On 714 neutral-name documents and 776 questions, character recall@5 was 0.448228 and character precision@5 was 0.0274. All returned windows matched their input documents. AMB's placement scorer strips whitespace and may map repeated passages to their first occurrence. We retained its 33,503 unplaced-character count.

- `ai-memory-book-identity` resolves the caller's name candidates against aliases inferred from each eligible user's short note headers. Explicit tags take precedence. Numbered objects and compound relation names are kept together, and fuzzy lookups can use a restricted single edit. The resolved terms feed native recall with an internal prefix budget of 8,192 characters, up from 2,400. The caller's k still applies before filtering. On the AMB single-turn port this passed 77/77, including 43/43 active, 25/25 structural and 9/9 trivially empty. Four blank queries were handled directly by the harness. Precision and recall were both 1.0 across 43 defined values. The heuristic can miss aliases and misread ordinary sentences. Of 24 separate synthetic development lookups it matched 23 exactly.
- `ai-memory-book-passage` splits a named source from a question at a semicolon, ranks works with FTS5 and retrieves the stored source session. Within that source, a local lexical ranker uses weighted term and phrase matches, an English business glossary, spelling similarity and definition syntax. It returns a whole short source or up to five disjoint contiguous source windows. This ranker replaces native page ordering. It still cannot recover from selecting the wrong source. The full mini run returned 2,824 excerpts across 776 questions. Character recall@5 was 0.784196 and precision@5 was 0.0408. The maximum joined content was 4,096 cl100k_base tokens. The upstream locator reported 47,124 unplaced characters, including whitespace normalization. Every excerpt was verified against its original source.

## Selection and disclosure

The initial two published-format files replaced [the earlier pair](https://github.com/Afloat16/agent-memory-benchmark/tree/378f92ebb94d73b038541eb99321689cf5ed704d). These were **public development runs**. We inspected public queries, note formats and failure patterns and iterated on the same tasks. The intermediate short-note variants passed 62, 71 and 75 cases. Earlier passage prototypes used the existing directory and public scorer before a fresh complete run. These scores cannot establish blind generalization. The providers use document text and caller inputs. They do not consult reference answers, evaluation labels, external IDs as search terms or question-specific exceptions. No category, oracle or question limits were used. The legal corpus archive SHA-256 was `27431be37db9b1db23f8ab790a42d076adb1f72d7f9e7562e36a10573405f88d`. One partial run of the older native baseline was discarded. Timings reflect shared resources and local audit logging.

Results are submitted for review. Website publication remains with the maintainers.

## Round 3: section-aware source retrieval

The preceding LegalBench-RAG publication is `ai-memory-book-sections`, replacing the prior passage result. Its result and provider remain available beside the newer v2 row. Its complete fresh run ingests all714 neutral-name documents and scores all776 questions with the unchanged upstream scorer: **0.8580086302274574 mean marked-character recall@5**. The previous passage score was0.7841957493193175. The unchanged identity result remains77/77 on the AMB PrecisionMemBench port. These are submitted measurements, not accepted public ranks.

The section provider adds SQLite Porter normalization, title-to-section anchoring, neighboring paragraph relevance, and a source-routing fallback that requires two independently supported initialisms. It retrieves actual MemoryBook session text and returns at most five disjoint contiguous excerpts within4096 joined cl100k_base tokens. It retains the prior general glossary and source-first architecture. It neither reads gold evidence nor uses document IDs, benchmark categories, or answer strings to rank.

A deterministic document split was frozen before this round:267 development questions and509 check questions, with all714 documents always searchable. Development recall rose76.0476%→87.1043%; check recall rose79.6638%→85.1171%. The full comparison has115 gains,35 regressions, and626 ties. All regressions and248 incomplete-coverage cases are preserved in the project report. Of776 questions,698 have some marked-character overlap and528 have complete coverage. The698 count is not a count of fully correct answers. The public corpus had been evaluated in earlier rounds, so this is not a new private holdout. No weights changed after this round's full evaluation.

The frozen provider SHA-256 is `035bf2b0184c9ecc9d599a85ddda7e2c709264cd58add1650911a3cfb06ac4e4`. Six independent synthetic contracts cover scope, source identity, source-text spans, Unicode and tiny budgets, section context, and mixed cached/new tokens after eviction. All776 scoring decisions and all714 stored source sessions were independently replayed. The canonical source-receipt SHA-256 is `3101a02fe46ad0a8e2af8d65fc7d7c9b78872bf6a7aa6d4b7b6e532c73cdcf85`.

The first source-pinned clean replay is documented in [AI-Memory-Book PR9](https://github.com/Afloat16/AI-Memory-Book/pull/9), with the full development ledger, negative neural screen, original scores, receipts, and replay command. Publication compression removes only raw_response fields; individual contexts, scores, metadata, and counts are unchanged. Timings are shared-host observations and cannot establish a speed improvement.


## Round 4: general section aliases with a fresh hosted replay

The selected `ai-memory-book-sections-v2` provider adds three general alias
groups for retention and recording, ordinary business operations, and auditing
and inspection. Direct query matches keep their original larger weight.
The source router, section scoring weights, original-source extraction and
window allocation remain unchanged. This provider is opt-in; the v1 provider
and its published-format result are retained.

A [complete hosted run](https://github.com/Afloat16/AI-Memory-Book/actions/runs/48710633761)
from source commit `e2c67181250f302601c2b2b453bfcbbd6f81a41b` freshly ingested all
**714 original neutral-name documents** and evaluated all **776 questions**.
The unchanged upstream scorer measured **0.8640706447935782 mean
marked-character recall@5**, or **86.4071%**, up from v1's **85.8009%** by
**0.6062 percentage points**. There are nine improvements, three regressions
and 764 ties. The 703 positive-overlap cases are not a count of fully correct
answers; 534 questions have complete marked-character coverage.

| Partition | Questions | Sections v1 | Sections v2 |
|---|---:|---:|---:|
| Development | 267 | 87.1043% | 87.7853% |
| Historical check | 509 | 85.1171% | 85.6841% |
| Complete mini suite | 776 | 85.8009% | 86.4071% |

Selection used only the existing development partition. An expanded-heading
screen regressed and a definition-phrase ablation had no incremental gain;
both are retained in the development history. The alias-only source was frozen
before the full check, with no subsequent ranking edits. A separate v3 diversity
experiment, selected from six predetermined development probes, improved
development to 88.3329% but scored 86.3803% on the complete check. It failed its
predeclared promotion rule and was rejected. V2 remains selected.

These are previously exposed public tasks. The 509-question historical check
is not a new hidden holdout, and the small aggregate gain does not establish
statistical significance. The comparable neutral-filename Hindsight reference
remains higher at **87.2241%**. No accepted leaderboard position or
answer-generation accuracy is claimed.

The hosted source auditor independently replayed every frozen route, source
window and score with the unchanged AMB implementation. All returned text is
an exact original-source slice, spans do not overlap, caller scopes match,
no query returns more than five excerpts, and the maximum joined content is
4,096 `cl100k_base` tokens. Audits with ordinary Python and `python -O` produce
identical reports. Twelve control/tamper tests pass under `python -OO`.
A separate audit verifies all 714 persisted native sessions and document
directory entries against the original corpus. Its stored-source receipt
SHA-256 is `4114dad7fdedff203766fa28427d29a618afb25ead9082a9895aa3480f650732`.

The upstream package contains the frozen candidate byte-for-byte: SHA-256
`8773283ef97feee25842b5ea3b7897a2ea866ebb1cfbdd717d728300d4092efb`.
The complete fork provider suite passes **43 tests**, including five new
contracts for alias retrieval, caller/source isolation, tiny Unicode budgets,
source-cache reset and query-history independence. Source and test mapping is
recorded in `AI_MEMORY_BOOK_V2_PORT.json`.

The [frozen development and audit sources](https://github.com/Afloat16/AI-Memory-Book/tree/653dce2fc023fadbf422fb77e62c09f6017edc17/benchmarks/reports/round4-20261211/legalbench-rag)
and [complete hosted evidence](https://github.com/Afloat16/AI-Memory-Book/tree/ada93ff57ef7b20dba440a98da718c48e91d54c6/benchmarks/reports/round4-20261211/legalbench-rag/hosted-v2)
retain the unsuccessful attempts, all per-query outcomes, complete official
results, actual retrieval receipts, environment, source audit, optimized audit,
tamper tests and stored-source verification. The original Actions artifact is
`16486666220`, archive SHA-256
`84d1ec5cae8a442bf40689a602ea37ebed4e53f97790dce1da8cf651a2927de1`.

`AI_MEMORY_BOOK_V2_PACKAGING.json` verifies all 776 publication records against
that hosted result. Publication removes only each row's `raw_response` field;
the standard retrieval/context averages were recomputed and remained
unchanged. Every other field is identical. One new result row is appended to
the manifest, preserving all 94 existing entries. The observed hosted mean
retrieval time is 58.4 ms and mean rendered context is 3,434.5 tokens; these
shared-host timings do not establish a speed improvement. Website publication
and acceptance remain with the maintainers.
