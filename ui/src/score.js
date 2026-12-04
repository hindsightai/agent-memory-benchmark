// What a headline number is. Judged and MCQ datasets score "accuracy"; knowledge-bank
// retrieval datasets score a ranked metric ("ndcg@10", "recall@10"). The number lives in the
// same `accuracy` field either way, so every place that shows it labels it with this.

export const isAccuracy = type => !type || type === 'accuracy'

export const scoreLabel = type =>
  isAccuracy(type) ? 'Accuracy' : type.replace(/^ndcg/i, 'NDCG').replace(/^recall/i, 'Recall')

// Accuracy as a percentage; ranked metrics on the 0–100 scale leaderboards print (62.25), no "%".
export const fmtScore = (v, type) =>
  v == null ? '—' : isAccuracy(type) ? (v * 100).toFixed(1) + '%' : (v * 100).toFixed(2)

export const isKnowledge = catalogDataset => catalogDataset?.section === 'knowledge'

// The leaderboard's four sections: the kind of agent a benchmark tests memory for. Scores are
// never compared across sections; each benchmark declares its own metrics.
export const SECTIONS = [
  { key: 'interaction', label: 'Interaction',
    who: 'An agent talking with a person in real time. The person is waiting, so memory gets seconds at most. It usually runs on a mid-tier model, serves the same people again and again, and a wrong memory is said straight to them.',
    examples: ['Customer support', 'Personal assistants', 'Voice agents', 'Companion apps'],
    tests: 'Each question gets one memory search, an answer model replies, and an LLM judge grades the reply. Search time and context size are recorded too.' },
  { key: 'deep-work', label: 'Deep work',
    who: 'An agent given a hard task and the time to finish it. It runs for minutes to hours on a strong model, searches memory as often as it decides to, and can check what memory tells it. It runs a few times, so getting it right matters more than the cost of a run.',
    examples: ['Coding agents', 'Research agents', 'Data analysis'],
    tests: 'A real coding agent fixes bugs whose obvious fix fails a hidden test. AMB counts the corrections it needs until the tests pass, plus cost and time per task, with and without memory.' },
  { key: 'background', label: 'Background',
    who: 'An agent nobody watches. It runs thousands of times on a cheap model and the same tasks keep coming back, so what it learns once pays off many times. A wrong memory repeats silently, at scale.',
    examples: ['Ticket triage', 'Inbox sorting', 'Monitoring and alerts'],
    tests: 'In progress: a ticket-triage benchmark where a cheap model works through a long stream of tickets, scored on quality per dollar over the whole stream.' },
  { key: 'knowledge', label: 'Knowledge',
    who: 'Not an agent but the library many agents read from: documents, PDFs, images, video and email go into a knowledge bank and get searched. Only the search is scored, on the ranking that comes back, with no answer model and no judge.',
    examples: ['Document search', 'Enterprise PDFs', 'Personal archives'],
    tests: "A corpus goes into a knowledge bank, and each query's ranked results are scored against the dataset's own labels. No answer model, no judge." },
]

// Section of a catalog dataset; each dataset declares it, older catalogs fall back by score type.
export const sectionOf = catalogDataset =>
  catalogDataset?.section ?? ((catalogDataset?.score_type ?? 'accuracy') !== 'accuracy' ? 'knowledge' : 'interaction')
export const sectionInfo = key => SECTIONS.find(s => s.key === key)

// What success means on a dataset, headline first. Each dataset declares its own; there is no default.
export const metricsOf = catalogDataset => catalogDataset?.metrics ?? []
export const headlineOf = catalogDataset => metricsOf(catalogDataset)[0]

export function metricValue(entry, metric) {
  const v = entry?.[metric.key]
  if (v == null) return null
  if (!metric.per_task) return v
  return entry.tasks ? v / entry.tasks : null
}

export function fmtMetric(v, metric) {
  if (v == null) return '—'
  switch (metric.unit) {
    case 'percent': return (v * 100).toFixed(1) + '%'
    case 'score':   return (v * 100).toFixed(2)
    case 'ratio':   return v.toFixed(3)
    case 'ms':      return v >= 1000 ? (v / 1000).toFixed(1) + 's' : Math.round(v) + 'ms'
    case 'tokens':  return v >= 1000 ? (v / 1000).toFixed(1).replace(/\.0$/, '') + 'k' : String(Math.round(v))
    case 'usd':     return '$' + (v < 0.1 ? v.toFixed(3) : v.toFixed(2))
    case 'seconds': return v < 120 ? v.toFixed(0) + 's' : (v / 60).toFixed(1) + 'm'
    default:        return v.toFixed(2)
  }
}

// Units spread over orders of magnitude are drawn on a log axis.
export const logUnit = metric => ['usd', 'seconds', 'ms', 'tokens'].includes(metric.unit)

// a is better than b on this metric
export const better = (a, b, metric) => metric.higher_is_better ? a > b : a < b

// Leaderboards that publish one number over several splits (ViDoRe's 8 tasks, MIRACL's 18
// languages) compare to the mean over the splits. Add that mean as the dataset's average split,
// one row per run that covers every split; a run missing a split gets no average.
export function withAverageSplit(entries, catalogDataset) {
  const avg = catalogDataset?.average_split
  const splits = catalogDataset?.splits ?? []
  if (!avg || !splits.length) return entries
  const runs = {}
  for (const e of entries) {
    if (!splits.includes(e.split) || e.accuracy == null) continue
    ;(runs[e.run_name + '||' + e.mode] ??= {})[e.split] = e
  }
  const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length
  const averages = Object.values(runs)
    .filter(bySplit => splits.every(s => bySplit[s]))
    .map(bySplit => {
      const parts = splits.map(s => bySplit[s])
      const times = parts.map(p => p.avg_retrieve_time_ms).filter(v => v != null)
      return {
        ...parts[0],
        split: avg,
        path: null, // no single result file: open a split to drill into queries
        average_of: parts.length,
        accuracy: mean(parts.map(p => p.accuracy)),
        total_queries: parts.reduce((a, p) => a + (p.total_queries ?? 0), 0),
        correct: parts.reduce((a, p) => a + (p.correct ?? 0), 0),
        ingestion_time_ms: parts.reduce((a, p) => a + (p.ingestion_time_ms ?? 0), 0),
        ingested_docs: parts.reduce((a, p) => a + (p.ingested_docs ?? 0), 0),
        avg_retrieve_time_ms: times.length ? mean(times) : null,
      }
    })
  return [...entries, ...averages]
}
