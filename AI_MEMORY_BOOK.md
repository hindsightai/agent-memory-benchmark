# AI-Memory-Book retrieval

[AI-Memory-Book](https://github.com/Afloat16/AI-Memory-Book) is a local, source-addressed SQLite FTS5 archive. The providers use CPU lexical search. They need no embedding, answer or judge service. Each run creates private SQLite files, an ID map and raw retrieval logs under its own `_store`. Keep these files local. The five published-format result files use the ordinary AMB context and scoring fields. The opt-in guarded and batched LegalBench rows are added alongside the retained v1 and v2 rows and the unchanged identity result. The earlier stages below retain their original measurements and limitations.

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

## Round 7: occurrence-preserving allocation with fresh official validation

The new opt-in `ai-memory-book-sections-guarded` provider retains the existing
source router and v2 lexical scorer. It proposes the previously frozen
frontload-150 allocation, then accepts it only when every complete occurrence
of a query term or exact query number covered by the v2 windows remains
covered. Missing anchors, or no baseline anchors, return the exact v2 windows.
The guard reads source text, the caller's question and limits, and candidate
spans. It has no benchmark-ID, category, reference-answer, policy-selection or
query-history inputs. It does not replace v2 or change another provider's
global functions. Preserving query occurrences does **not** guarantee that all
relevant evidence remains covered; the individual losses below are retained.

The [complete fresh official run](https://github.com/Afloat16/AI-Memory-Book/actions/runs/49075657672)
used source commit
[`fee80a8d0cc390a18d81fb9b25e6bb345bb0da32`](https://github.com/Afloat16/AI-Memory-Book/commit/fee80a8d0cc390a18d81fb9b25e6bb345bb0da32)
and pinned AMB commit `100c6c0725645b2a3199bf972fb0ad42ded1d0bd`. It created a new
native store from **714 original neutral-name documents**, then evaluated all
**776 questions** through the unchanged official CLI, retrieval mode and
scorer. Its single authorized official invocation passed source, response,
runtime, and complete actual-store audits. It made no paid model calls.

The raw official result measures **0.8672520422724045 mean marked-character
recall@5**, or **86.72520422724045%**. That is **0.3181397479 percentage points**
above v2's 86.4070644794%. There are **17 gains, 15 regressions and 744 ties**.
The 703 cases with positive marked-character overlap are not 703 completely
correct answers; **538** cases have full marked-character coverage.

| Partition | Questions | Sections v2 | Guarded | Change (percentage points) |
|---|---:|---:|---:|---:|
| Development | 267 | 87.7853% | 88.0730% | +0.2877 |
| Historical check | 509 | 85.6841% | 86.0182% | +0.3341 |
| Complete mini suite | 776 | 86.4071% | 86.7252% | +0.3181 |

These remain exposed public development tasks. The 509-question historical
check is not a fresh hidden holdout, and neither this execution nor its small
gain establishes blind generalization or statistical significance. The
historical `privacy_qa` group declines from **93.7570% to 93.6880%**. All 15
individual losses remain in the complete official result and the loss audit:
`privacy_qa-5`, `privacy_qa-83`, `privacy_qa-88`, `privacy_qa-89`,
`privacy_qa-94`, `privacy_qa-146`, `privacy_qa-179`, `privacy_qa-186`,
`privacy_qa-189`, `maud-430`, `maud-443`, `maud-516`, `maud-558`,
`cuad-659`, and `cuad-690`. The largest loss is `maud-430`, from
0.9914675767918089 to 0.5119453924914675 marked-character recall.

The comparable neutral-filename Hindsight reference is still higher at
**87.22407028837523%**, leaving a **0.4988660611-point** gap. The 94.9662%
Hindsight filenames profile reveals different information and is not the
comparison protocol here. No first-place position, organizer acceptance,
answer-generation accuracy or live website publication is claimed.

### Native evidence, source identity and observed costs

Every one of the 776 actual returned responses matches the frozen replay's
route, exact original-source spans, score, correctness flag and scoring
reason; every complete guard receipt also matches. Returned spans are
nonoverlapping, respect the caller's scope, and contain at most five excerpts.
The separate store audit reads all 714 actual native sessions and directory
entries and compares their complete content with the original documents.
The canonical stored-source receipt SHA-256 remains
`4114dad7fdedff203766fa28427d29a618afb25ead9082a9895aa3480f650732`.

The observed ingestion time is **50,792.3 ms**; mean actual retrieval time is
**90.2 ms**, including receipt logging. Mean official rendered context is
**3,435.6 tokens**, and its maximum is **4,172 tokens**. The caller's
**4,096-token cap applies to the joined original excerpts**, whose maximum
is exactly 4,096, not to the official wrapper headers. These are measurements
from this run; earlier v2 timings are not substituted, and cross-host timing
differences do not establish a speed improvement.

The frozen canonical files are copied byte-for-byte into the ordinary AMB
package:

| Canonical project source | Installed AMB file | SHA-256 |
|---|---|---|
| `benchmarks/amb_sections_guarded_core.py` | `src/memory_bench/memory/ai_memory_book_sections_guard_core.py` | `11f6121f490034918349e27f2ae679b5ef5d3dbab0d946a7c7aacb430cfba54b` |
| `benchmarks/amb_sections_guarded_provider.py` | `src/memory_bench/memory/ai_memory_book_sections_guarded.py` | `755130e0e398a16510c656935fd5e4dd4fe163dd38d52dcf72603c18d47182b7` |

The [earlier explicit report-to-package adaptation](https://github.com/Afloat16/AI-Memory-Book/blob/fee80a8d0cc390a18d81fb9b25e6bb345bb0da32/benchmarks/reports/round7-20261213/legal-coverage-guard/full-validation/official-validation/PORT.json)
is distinct from this byte-identical transfer. Runtime imports use only the
standard `memory_bench` and `memory_book` packages, with no report checkout or
dynamic path loading. `AI_MEMORY_BOOK_GUARDED_PORT.json` records the source
mapping, nine mandatory provider contracts and package-validation status.
The tests retain exact synthetic source spans and SHA-256 hashes of complete
guard receipts generated independently by the original frozen report
implementation: 19 window cases and six direct occurrence-guard cases. Their
fixture loads no benchmark questions or reference answers.

The complete local native-provider suite passed **52 tests with zero failures,
errors or skips**, including the nine new guarded contracts and all 43 previous
contracts. [The raw test log](reports/ai-memory-book-guarded-20261214/native-provider-tests.log),
[machine receipt](reports/ai-memory-book-guarded-20261214/native-provider-validation.json)
and [environment notes](reports/ai-memory-book-guarded-20261214/environment-notes.json)
retain the observed validation evidence. The existing optional Mem0/Qdrant
import deferral was applied only for this local minimal-dependency environment
and both modules were restored byte-for-byte afterward. The 121.944-second
test body and 312.534-second whole process are validation measurements, not a
controlled speed comparison.

### Reproduction and additive publication

Use the native core and setup described above, leave `AMB_LEGALBENCH_NAMES`
unset, and run:

```bash
export MEMORY_BOOK_TEXT_BACKEND=native
unset AMB_LEGALBENCH_NAMES AMB_PMB_RETURN_CAP
uv run --no-sync python -m unittest discover -s tests -p 'test_ai_memory_book*.py' -v
uv run --no-sync amb run --dataset legalbench-rag --split mini --memory ai-memory-book-sections-guarded --name ai-memory-book-sections-guarded
```

The frozen [development and validation sources](https://github.com/Afloat16/AI-Memory-Book/tree/fee80a8d0cc390a18d81fb9b25e6bb345bb0da32/benchmarks/reports/round7-20261213/legal-coverage-guard)
and the [original run's artifacts](https://github.com/Afloat16/AI-Memory-Book/actions/runs/49075657672)
retain the rejected experiments, historical partitions, original-source
receipts, all per-query outcomes and all 15 losses. The full raw official
result SHA-256 is
`899a113f5a76bb1799126022c7beddb58b938e780a5c2a6153430767de430080`;
its immutable gzip SHA-256 is
`43124b306193eed43c1ee3044c2415637d4cef34f64e170b78ae3d3bc07e90cc`.

The [recovered original evidence bundle](https://github.com/Afloat16/AI-Memory-Book/tree/2e8b091266b39f6c48b31e3d404f0bc944013dec/benchmarks/reports/round8-20261214/official-recovery)
is published at commit `2e8b091266b39f6c48b31e3d404f0bc944013dec`.
The bundle contains the exact 4,658,592-byte hosted artifact ZIP, with SHA-256
`3d001e097f8f45eb21f105d2a95c3edd9b837b4584d34e92888b2ace9b4d47c2`,
the frozen references and an independent receipt verifier. Its 55,941 passing
integrity, arithmetic and receipt assertions are not a count of unit tests.
The archive retains the full raw official result and all 15 losses. The
original native database files were not included in the hosted artifact:
their complete source audit ran in the hosted job, and recovery checks the
retained receipts without claiming another direct database read. The JSON
provenance files record the evidence archive's publication state.

`AI_MEMORY_BOOK_GUARDED_PACKAGING.json` verifies the published gzip against
that complete raw result. Publication removes only **776 null `raw_response`
fields**; the standard mean retrieval/context fields are recomputed and
unchanged. Every other field and all 776 records remain equal. One new
manifest row is appended, retaining all previous **95 entries** and every
previous output blob, including v1, v2 and identity. The retained output tree
has 116 tracked files, including 95 compressed results. A sparse checkout's
absent output files are preserved by their Git index/base-tree blob identities;
the publication CLI is not used to rebuild a partial local manifest. The
private native `_store` is not included. Maintainers retain control of review,
Blob hosting and website publication.

## Round 9: exact guarded retrieval with batched anchor normalization

The new opt-in `ai-memory-book-sections-batched` provider shares the unchanged
section ranking between the two allocation paths and batches normalization of
the complete source-word occurrences used by the guard. It retains original
word boundaries, full-occurrence containment, repeated occurrences, numeric
anchors, Porter-cache behavior and the complete guard receipt. Its source
router, lexical weights, frontload-150 allocation, limits and original-source
extraction remain unchanged. The implementation reads source text and caller
inputs; it does not read gold evidence, benchmark labels, expected windows,
query-specific rules or a stored answer cache.

The [fresh official hosted run](https://github.com/Afloat16/AI-Memory-Book/actions/runs/49304640228)
used project source
[`945a7163d7584654447f8ca8ada486b2775cda2c`](https://github.com/Afloat16/AI-Memory-Book/commit/945a7163d7584654447f8ca8ada486b2775cda2c)
and AMB base `595afd0c78c6721339880a2145b8087db6081310`. One official CLI invocation
freshly ingested **714 original neutral-name documents** into the actual native
store and evaluated **all 776 questions** with the unchanged original loader,
retrieval mode and scorer. It used Python 3.12.16, SQLite 3.46.1, GCC native code,
tiktoken 0.12.0 and the pinned `cl100k_base` encoding, with no paid model calls.
The [frozen execution sources and protocol](https://github.com/Afloat16/AI-Memory-Book/tree/945a7163d7584654447f8ca8ada486b2775cda2c/benchmarks/reports/round9-20261214/official-batched)
remain available at that immutable source commit.

The actual official result preserves **0.8672520422724045 mean marked-character
recall@5**, or **86.7252%**. The independent audit's `statistics.mean` is
0.8672520422724044, one binary64 rounding unit below the CLI's `sum(scores)/776`;
the published result retains the CLI value unchanged. Every per-query route,
source window, score, correctness flag, reason, joined-token count and complete
guard receipt matches the frozen guarded references. **This is exact quality
preservation, with no new quality gain.** The 703 positive-overlap and 538
complete-coverage counts are unchanged. All 17 gains, 15 losses and 744 ties versus
v2 remain visible in the [complete loss record](reports/ai-memory-book-batched-20261214/individual-losses.json),
including the historical `privacy_qa` decline already disclosed above.

The observed native ingestion time is **22,907.3 ms** and mean actual retrieval
time is **69.0 ms**, including provider receipt logging. These are measurements
from this single official run, not a controlled speedup over the earlier 90.2 ms
run or another host. Mean official rendered context is **3,435.6 tokens**, with
a maximum of **4,172**. The **4,096-token cap** applies to the joined original
excerpts, not the extra official wrapper headers. The independent synthetic
timing experiment and source-layer replay are separate evidence; their timings
are not substituted into this official result.

### Native contracts and complete audits

The hosted independent runtime passed **65 native provider tests: all 52 existing
upstream tests and 13 authored batched tests**, with zero failures, errors or
skips. The portable 13 test file changes only two import paths from the current
project tests. It loads the real AMB package copies and uses the frozen guarded
implementation as its differential reference, without benchmark questions or
gold-derived fixtures. The [raw hosted log](reports/ai-memory-book-batched-20261214/native-provider-tests.log),
[machine receipt](reports/ai-memory-book-batched-20261214/native-provider-validation.json)
and [actual runtime observation](reports/ai-memory-book-batched-20261214/hosted-runtime.json)
are copied unchanged from the hosted artifact.

The [actual-response audit](reports/ai-memory-book-batched-20261214/official-source-audit.json)
checks all 776 returned source slices, exact frozen scores, scopes, rendered
contexts and complete guard/anchor receipts. The separate
[actual-store audit](reports/ai-memory-book-batched-20261214/official-store-audit.json)
reads every native session and directory full-text row and verifies all 714
original contents and source mappings. Its canonical full-content receipt
remains `4114dad7fdedff203766fa28427d29a618afb25ead9082a9895aa3480f650732`.
The original native databases are not bundled in the publication artifact;
the complete database audit occurred in the hosted job. Publication verifies
the retained evidence without claiming another database read or another run.

The official host used a small wrapper to add its registry key. After adding
the normal import and registry key to this package, a separate
[registry smoke](reports/ai-memory-book-batched-20261214/registry-smoke.json)
successfully imported the ordinary registry and instantiated one actual
batched provider using current native code. It did not import the official
wrapper, prepare a store, ingest, retrieve, score, run another test suite or
repeat a timing experiment. Optional Mem0/Qdrant imports were deferred only in
a fresh isolated source copy; the staged production modules were unchanged.

### Byte-identical port and additive result

`AI_MEMORY_BOOK_BATCHED_PORT.json` records the exact three portable files:

| AMB file | SHA256 |
|---|---|
| `ai_memory_book_sections_optimized_core.py` | `155b6fcde24cc764c5466b3d4a4e9910666cfb522c445c819a5ce259c827e69b` |
| `ai_memory_book_sections_batched_core.py` | `8c8bcba94e8b9a0ff8c4a15924dc70b302c38a5ef9771e13138cf3b5b88339e1` |
| `ai_memory_book_sections_batched.py` | `b112e708a91500706c405820464305d07ae6053e4a91da4797dd58904c2fcee4` |

The adapter version is `session-sections-guarded-shared-batched-v1`; the core
implementation is `shared-ranking-batched-anchors-v1`. Registration adds one
new opt-in key. Every prior provider, registry key, catalog variant and output
is retained. A normal installed AMB invocation uses
`uv run --no-sync amb run --dataset legalbench-rag --split mini --memory ai-memory-book-sections-batched --name ai-memory-book-sections-batched`;
the linked frozen host sources specify the exact native environment, source,
data and tokenizer pins used by this measurement.

The original official artifact is `16762510352`: **4,691,264 bytes**, SHA256
`96f0f9506dce21211881094d26e2eb55d8201277e2a6ebb8f23fe3b6fe2ef1dd`.
All 47 payload files and its inventory were verified. The original raw-result
gzip SHA256 is `1f5ee4b25c3272bc947b99fd30321a346877d404450ff8e2a40e748b2dcf90ef`;
its uncompressed SHA256 is
`b1f93ce27bc45144e388d026eff06e9409e2abfab76a09d3fb534567ecc77e0b`.
The provenance record distinguishes the immutable execution source/run from
the project's later evidence-report publication; it does not invent a future
report commit.

`AI_MEMORY_BOOK_BATCHED_PACKAGING.json` verifies that publication removes only
**776 null `raw_response` fields**. Every other field and all 776 query records
remain identical; the standard cost averages are recomputed and unchanged.
Deterministic gzip uses `mtime=0`. Exactly one row is appended, preserving all
**96 existing manifest entries and 117 existing output blobs**. The resulting
tree contains 97 manifest rows and 118 output files. All old guarded, v2, v1 and
identity results retain their original bytes and costs. The sparse-checkout
manifest is not regenerated from an incomplete set of local outputs.

All 776 questions remain exposed historical material. This run establishes
native-provider transfer and exact guarded behavior on those records, not
hidden-holdout generalization. The neutral-filename Hindsight reference remains
higher. No first-place position, accepted organizer rank, answer-generation
accuracy, Blob upload or live website publication is claimed. Maintainers
retain control of the submission's review and publication.

## December 18 · heading-based routing

The new opt-in provider `ai-memory-book-heading` applies the product's
[HeadingIndex](https://github.com/Afloat16/AI-Memory-Book/blob/aeb81a1e6021219d57b400f06710dee8f674cbd5/src/memory_book/source_routing.py)
to each caller's source introductions. This prioritizes long literal
matches and numbered titles over spurious initialisms. If a mixed-case
name has no literal occurrence, the provider can also select a unique
heading that pairs the start of a compound name with the following word.
This heuristic can conflate similarly named organizations. It still picks
one document. The existing batched section selector, ingestion, token limits,
runner and evaluator are unchanged. No filenames, IDs, reference spans,
query groups, or gold answers are ranking features.

Two fresh public development runs gave 0.8850722842763996 mean marked
character recall@5 and 0.0469 precision@5. The 776 results were identical
except for timing. All 714 documents used neutral filenames. 717 questions
had some overlap and 551 had full coverage. Compared with the batched
result, 14 improved, 762 tied and none regressed. All 2,768 returned spans
were exact slices in both runs. The unchanged whitespace-based locator
reported 46,238 unplaced characters. The token cap applies to the joined
passages. The harness's rendered context also includes source labels.

These are author-run development results. Public failures informed the
method. The current upstream reference for neutral filenames measures
0.8722407028837523. The separate file-name-assisted configuration measures
0.949661542268739. No official position is claimed. See
[packaging and comparisons](AI_MEMORY_BOOK_HEADING_PACKAGING.json).
The new row appends one run to the existing manifest and keeps earlier
results. To reproduce with the full AMB installation above, use the newer
product revision and a fresh working directory for the run.

```bash
git -C ../ai-memory-book-core checkout --detach aeb81a1e6021219d57b400f06710dee8f674cbd5
CC=gcc MEMORY_BOOK_BUILD_NATIVE=1 uv pip install --no-deps -e ../ai-memory-book-core
export MEMORY_BOOK_TEXT_BACKEND=native
unset AMB_LEGALBENCH_NAMES
uv run --no-sync python -m unittest discover -s tests -p 'test_ai_memory_book*.py'
uv run --no-sync amb run --dataset legalbench-rag --split mini --memory ai-memory-book-heading --name ai-memory-book-heading
```

We ran the original EvalRunner, RetrievalMode and LegalBenchRagDataset
directly with Python 3.12.16, SQLite 3.55.0, tiktoken 0.12.0 and native text.
The local launcher skipped unrelated provider imports and made LLM judging
unavailable. Seventy tests passed with the AI-Memory-Book registry entries
isolated, including five new synthetic contracts. No model calls were made.
