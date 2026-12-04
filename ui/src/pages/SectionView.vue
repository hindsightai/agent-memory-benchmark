<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useHead } from '@unhead/vue'
import { fetchManifest, fetchExternalResults } from '../api.js'
import { withAverageSplit, sectionOf, sectionInfo, headlineOf, metricValue, fmtMetric, better } from '../score.js'

import Card from '@/components/ui/card.vue'
import BarChart from '@/components/ui/bar-chart.vue'
import TopNav from '@/components/ui/top-nav.vue'
import PageBand from '@/components/ui/page-band.vue'
import UiTable from '@/components/ui/table.vue'
import TableHeader from '@/components/ui/table-header.vue'
import TableBody from '@/components/ui/table-body.vue'
import TableRow from '@/components/ui/table-row.vue'
import TableHead from '@/components/ui/table-head.vue'
import TableCell from '@/components/ui/table-cell.vue'

const route  = useRoute()
const router = useRouter()
const sectionKey = computed(() => route.params.section)
const section    = computed(() => sectionInfo(sectionKey.value))

useHead({ title: computed(() => `${section.value?.label ?? 'Section'} — AMB`) })

const manifest        = ref([])
const catalog         = ref({ datasets: {}, providers: {} })
const externalResults = ref({})
const loading = ref(true)
const error   = ref(null)
let pollTimer = null

async function load() {
  try {
    const [m, c, e] = await Promise.all([fetchManifest(), fetch('/api/catalog').then(r => r.json()), fetchExternalResults()])
    manifest.value = m; catalog.value = c; externalResults.value = e
    error.value = null
  } catch (err) {
    error.value = err.message
  } finally {
    loading.value = false
  }
}
onMounted(() => { load(); pollTimer = setInterval(load, 5000) })
onUnmounted(() => clearInterval(pollTimer))

const providerByKey = computed(() => {
  const map = {}
  for (const [family, p] of Object.entries(catalog.value.providers ?? {})) {
    if (p.variants) {
      for (const [variant, v] of Object.entries(p.variants)) map[v.key] = { family, variant, logo: p.logo }
    } else {
      const entry = { family, variant: null, logo: p.logo }
      map[family] = entry
      for (const alias of (p.aliases ?? [])) map[alias] = entry
    }
  }
  return map
})
// Every Hindsight setup (local, http, cloud, coding plugin) is one provider: comparisons keep its best.
const providerOf = memory => {
  if (memory === 'none' || memory === 'vanilla') return { label: 'no memory', logo: null }
  const info = providerByKey.value[memory]
  return { label: memory.startsWith('hindsight') ? 'hindsight' : info?.family ?? memory, logo: info?.logo ?? null }
}

// Datasets of this section: catalog order, only those with a run of ours, or published numbers
// (a ranked dataset only once AMB ran it, like the catalog does).
const datasets = computed(() =>
  Object.entries(catalog.value.datasets ?? {})
    .filter(([, d]) => sectionOf(d) === sectionKey.value && d.listed !== false)  // unlisted: reachable by link only
    .map(([name, info]) => {
      const metric = headlineOf(info)
      const headSplit = info.average_split ?? null
      let entries = withAverageSplit(manifest.value.filter(m => m.dataset === name), info)
      if (headSplit) entries = entries.filter(m => m.split === headSplit)
      const best = {}
      for (const item of entries) {
        const v = metricValue(item, metric)
        if (v == null) continue
        const { label, logo } = providerOf(item.memory)
        if (!best[label] || better(v, best[label].value, metric)) best[label] = { label, logo, value: v }
      }
      const rows = Object.values(best).sort((a, b) => metric.higher_is_better ? b.value - a.value : a.value - b.value).slice(0, 6)
      const runs = manifest.value.filter(m => m.dataset === name).length
      const hasExternal = !!externalResults.value[name] && info.score_type === 'accuracy'
      return { name, info, metric, headSplit, rows, runs, show: runs > 0 || hasExternal }
    })
    .filter(ds => ds.show))

// ── Comparison: providers × (dataset, split), each column on its dataset's headline metric ──
const showUnverified = ref(false)
const sortCol = ref(null)
const sortDir = ref('desc')
function toggleSort(col) {
  if (sortCol.value === col) sortDir.value = sortDir.value === 'asc' ? 'desc' : 'asc'
  else { sortCol.value = col; sortDir.value = 'desc' }
}
const sortIcon = col => sortCol.value === col ? (sortDir.value === 'asc' ? ' ↑' : ' ↓') : ''

const comparison = computed(() => {
  const columns = []
  const providers = {}
  const put = (label, logo, colKey, value, extra, metric) => {
    const p = (providers[label] ??= { label, logo, cells: {} })
    const cur = p.cells[colKey]
    if (!cur || (cur.unverified && !extra.unverified) || (cur.unverified === !!extra.unverified && better(value, cur.value, metric)))
      p.cells[colKey] = { value, ...extra }
  }
  for (const ds of datasets.value) {
    const splits = ds.info.splits ?? []
    const ours = withAverageSplit(manifest.value.filter(m => m.dataset === ds.name), ds.info)
    const ext = showUnverified.value && ds.info.score_type === 'accuracy' ? externalResults.value[ds.name] ?? {} : {}
    // A dataset with a headline split (the cross-split average) gets one column: that one.
    const used = ds.headSplit ? [ds.headSplit] : splits.filter(s => ours.some(m => m.split === s) || ext[s])
    for (const split of used) {
      const colKey = ds.name + '||' + split
      columns.push({ dataset: ds.name, split, colKey, metric: ds.metric })
      for (const item of ours.filter(m => m.split === split)) {
        const v = metricValue(item, ds.metric)
        if (v == null) continue
        const { label, logo } = providerOf(item.memory)
        put(label, logo, colKey, v, { unverified: false }, ds.metric)
      }
      for (const item of ext[split] ?? []) {
        if (item.accuracy == null) continue
        const { label, logo } = providerOf(item.memory)
        put(label, logo, colKey, item.accuracy, { unverified: true, source_url: item.source_url, title: [item.source_label, item.comment].filter(Boolean).join(' — ') }, ds.metric)
      }
    }
  }
  const best = {}
  for (const c of columns) {
    for (const p of Object.values(providers)) {
      const v = p.cells[c.colKey]?.value
      if (v != null && (best[c.colKey] == null || better(v, best[c.colKey], c.metric))) best[c.colKey] = v
    }
  }
  // Default order: how many columns a provider wins, then how many it ran.
  const wins = p => columns.filter(c => p.cells[c.colKey]?.value === best[c.colKey]).length
  const col = sortCol.value, dir = sortDir.value
  const rows = Object.values(providers).sort((a, b) => {
    if (col === null) return wins(b) - wins(a) || Object.keys(b.cells).length - Object.keys(a.cells).length
    if (col === 'provider') return (dir === 'asc' ? 1 : -1) * a.label.localeCompare(b.label)
    const av = a.cells[col]?.value, bv = b.cells[col]?.value
    if (av == null) return bv == null ? 0 : 1
    if (bv == null) return -1
    return dir === 'asc' ? av - bv : bv - av
  })
  const groups = []
  for (const c of columns) {
    const last = groups[groups.length - 1]
    if (last?.dataset === c.dataset) last.span++
    else groups.push({ dataset: c.dataset, span: 1, metric: c.metric })
  }
  const hasExternal = datasets.value.some(ds => ds.info.score_type === 'accuracy' && externalResults.value[ds.name])
  return { columns, rows, best, groups, hasExternal }
})
</script>

<template>
  <div class="min-h-screen bg-background">
    <TopNav :section="sectionKey" />

    <div v-if="!section" class="px-6 py-12 text-sm text-muted-foreground">Unknown section.</div>
    <template v-else>
    <PageBand :title="section.key === 'knowledge' ? 'Knowledge' : `${section.label} agents`">
      {{ section.who }}
      <div class="flex flex-wrap justify-center gap-1.5 mt-5">
        <span v-for="e in section.examples" :key="e" class="text-xs px-2.5 py-1 rounded border border-white/15 bg-white/5 text-stone-300">{{ e }}</span>
      </div>
    </PageBand>
    <div class="max-w-[1120px] mx-auto px-6 py-12 space-y-12">
      <!-- How this kind of agent uses memory (drawn in Giotto, exported to public/img/sections) -->
      <figure>
        <p class="eyebrow mb-2">How it works</p>
        <img :src="`/img/sections/${section.key}.svg`" :alt="`How ${section.label.toLowerCase()} ${section.key === 'knowledge' ? 'search' : 'agents'} use memory`"
             class="w-full h-auto rounded-md border border-border" />
        <figcaption class="text-[15px] text-muted-foreground leading-relaxed mt-3 max-w-3xl">
          <span class="font-semibold text-foreground">How AMB tests it.</span> {{ section.tests }}
        </figcaption>
      </figure>

      <div v-if="loading" class="text-muted-foreground text-sm animate-pulse">Loading…</div>
      <div v-else-if="error" class="text-destructive text-sm">{{ error }}</div>
      <template v-else>
        <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
          <Card v-for="ds in datasets" :key="ds.name"
                @click="router.push(`/dataset/${encodeURIComponent(ds.name)}`)"
                class="p-5 flex flex-col gap-4 cursor-pointer hover:border-primary/40 transition-colors">
            <div>
              <p class="eyebrow mb-1.5">{{ ds.metric.label }}<template v-if="ds.headSplit"> · {{ ds.headSplit }}</template></p>
              <h2 class="font-display font-bold text-foreground text-xl leading-snug tracking-tight">{{ ds.info.display_name ?? ds.name }}</h2>
            </div>
            <p class="text-sm text-muted-foreground leading-relaxed">{{ ds.info.description }}</p>
            <div v-if="ds.rows.length" class="mt-1">
              <p class="text-xs text-muted-foreground mb-2">{{ ds.metric.higher_is_better ? 'Higher' : 'Lower' }} is better</p>
              <BarChart :rows="ds.rows" :max="ds.metric.unit === 'percent' || ds.metric.unit === 'score' ? 1 : null"
                        :lower-better="!ds.metric.higher_is_better"
                        :format="v => fmtMetric(v, ds.metric)" label-width="w-24" />
            </div>
            <div class="flex items-center justify-between mt-auto pt-2 border-t border-border/50">
              <span class="text-sm text-muted-foreground/80">
                {{ ds.info.splits.length }} split{{ ds.info.splits.length !== 1 ? 's' : '' }} · {{ ds.runs }} run{{ ds.runs !== 1 ? 's' : '' }}
              </span>
              <span class="text-primary text-sm font-medium">Explore →</span>
            </div>
          </Card>
          <div v-if="!datasets.length" class="inset-section text-sm text-muted-foreground sm:col-span-2 lg:col-span-3">
            No benchmark yet.<template v-if="sectionKey === 'background'"> One built around ticket triage is in progress.</template>
          </div>
        </div>

        <section v-if="comparison.rows.length && comparison.columns.length > 1">
          <div class="flex items-center justify-between mb-4">
            <p class="font-display text-sm font-semibold uppercase tracking-wider text-muted-foreground/85">Comparison</p>
            <label v-if="comparison.hasExternal" class="flex items-center gap-2 cursor-pointer select-none">
              <span class="text-sm text-muted-foreground">Show unverified</span>
              <button @click="showUnverified = !showUnverified" class="relative w-8 h-4 rounded-full transition-colors"
                      :class="showUnverified ? 'bg-primary' : 'bg-border'">
                <span class="absolute top-0.5 left-0.5 w-3 h-3 rounded-full bg-white transition-transform" :class="showUnverified ? 'translate-x-4' : ''"></span>
              </button>
            </label>
          </div>
          <Card class="overflow-x-auto">
            <UiTable>
              <TableHeader>
                <TableRow>
                  <TableHead class="border-b-0"></TableHead>
                  <TableHead v-for="g in comparison.groups" :key="g.dataset" :colspan="g.span"
                             class="text-center border-l border-border/50 border-b-0 text-foreground font-semibold">
                    {{ catalog.datasets?.[g.dataset]?.display_name ?? g.dataset }}
                    <span class="block font-normal normal-case tracking-normal text-muted-foreground/70">{{ g.metric.label }}</span>
                  </TableHead>
                </TableRow>
                <TableRow>
                  <TableHead :sortable="true" @click="toggleSort('provider')">Provider{{ sortIcon('provider') }}</TableHead>
                  <TableHead v-for="c in comparison.columns" :key="c.colKey" :right="true" :sortable="true"
                             class="border-l border-border/50" @click="toggleSort(c.colKey)">{{ c.split }}{{ sortIcon(c.colKey) }}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                <TableRow v-for="p in comparison.rows" :key="p.label">
                  <TableCell :primary="true">
                    <div class="flex items-center gap-2 whitespace-nowrap">
                      <img v-if="p.logo" :src="p.logo" class="w-4 h-4 rounded object-contain shrink-0" @error="$event.target.style.display='none'" />
                      <span>{{ p.label }}</span>
                    </div>
                  </TableCell>
                  <TableCell v-for="c in comparison.columns" :key="c.colKey" :right="true"
                             class="tabular-nums border-l border-border/50"
                             :class="p.cells[c.colKey]?.value === comparison.best[c.colKey] ? 'font-bold text-primary bg-primary/5' : ''">
                    <template v-if="p.cells[c.colKey]">
                      {{ fmtMetric(p.cells[c.colKey].value, c.metric) }}
                      <a v-if="p.cells[c.colKey].unverified" :href="p.cells[c.colKey].source_url" target="_blank" rel="noopener"
                         class="text-ca" :title="p.cells[c.colKey].title || 'Unverified'">*</a>
                    </template>
                    <span v-else class="text-muted-foreground/30">—</span>
                  </TableCell>
                </TableRow>
              </TableBody>
            </UiTable>
          </Card>
          <p v-if="showUnverified" class="text-sm text-muted-foreground/80 mt-3"><span class="text-ca">*</span> Unverified — sourced from external papers, not independently reproduced.</p>
        </section>
      </template>
    </div>
    </template>
  </div>
</template>
