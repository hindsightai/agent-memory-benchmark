<script setup>
import { computed } from 'vue'
import { fmtMetric, logUnit } from '../../score.js'

// One pair of the benchmark's metrics: y (better at the top) against x. The page draws one of
// these for every pair. points: [{ key, group, label, logo, baseline, runs, values: [one per metric] }]
// Within a group, an arrow runs from the no-memory point (baseline) to every other point.
const props = defineProps({
  metrics: { type: Array, required: true },
  points:  { type: Array, required: true },
  yIdx:    { type: Number, required: true },
  xIdx:    { type: Number, required: true },
})

const yM = computed(() => props.metrics[props.yIdx])
const xM = computed(() => props.metrics[props.xIdx])
const yv = p => p.values[props.yIdx]
const xv = p => p.values[props.xIdx]

const W = 400, H = 300, L = 52, R = 12, T = 12, B = 42
const PW = W - L - R, PH = H - T - B

const shown = computed(() => props.points.filter(p =>
  yv(p) != null && xv(p) != null && (!logUnit(xM.value) || xv(p) > 0) && (!logUnit(yM.value) || yv(p) > 0)))

function domain(vals, metric) {
  let lo = Math.min(...vals), hi = Math.max(...vals)
  if (logUnit(metric)) return [lo / 1.4, hi * 1.4]
  const pad = (hi - lo) * 0.12 || Math.abs(hi) * 0.1 || 1
  lo -= pad; hi += pad
  if (metric.unit === 'percent' || metric.unit === 'score' || metric.unit === 'ratio') { lo = Math.max(0, lo); hi = Math.min(1, hi) }
  if (metric.unit === 'count') lo = Math.max(0, lo)
  return [lo, hi]
}
const frac = (v, [lo, hi], metric) => logUnit(metric)
  ? (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))
  : (v - lo) / (hi - lo)
const xDom = computed(() => domain(shown.value.map(xv), xM.value))
const yDom = computed(() => domain(shown.value.map(yv), yM.value))
const sx = v => L + frac(v, xDom.value, xM.value) * PW
// better at the top: high values up when higher is better, low values up when lower is better
const sy = v => { const f = frac(v, yDom.value, yM.value); return T + (yM.value.higher_is_better ? 1 - f : f) * PH }

function ticks([lo, hi], metric) {
  if (logUnit(metric)) {
    const out = []
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of [1, 2, 5]) { const t = m * 10 ** e; if (t >= lo && t <= hi) out.push(t) }
    return out
  }
  const raw = (hi - lo) / 4, mag = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map(k => k * mag).find(s => s >= raw)
  const out = []
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toPrecision(12))
  return out
}
const xTicks = computed(() => ticks(xDom.value, xM.value))
const yTicks = computed(() => ticks(yDom.value, yM.value))

const dots = computed(() => shown.value.map(p => ({ ...p, x: sx(xv(p)), y: sy(yv(p)) })))
const arrows = computed(() => {
  const out = []
  const byGroup = Object.groupBy(dots.value, d => d.group)
  for (const ds of Object.values(byGroup)) {
    const base = ds.find(d => d.baseline)
    if (base) for (const d of ds) if (d !== base) out.push({ key: base.key + '>' + d.key, x1: base.x, y1: base.y, x2: d.x, y2: d.y })
  }
  return out
})

// Labels: right, left, above or below, whichever hits no point and no label already placed.
const R_PT = 9, CHAR_W = 5.4, LINE_H = 12
const labels = computed(() => {
  const boxes = []
  const hit = b => b.x0 < L || b.x1 > W - R || b.y0 < T || b.y1 > H - B ||
    dots.value.some(d => d.x + R_PT > b.x0 && d.x - R_PT < b.x1 && d.y + R_PT > b.y0 && d.y - R_PT < b.y1) ||
    boxes.some(o => o.x0 < b.x1 && o.x1 > b.x0 && o.y0 < b.y1 && o.y1 > b.y0)
  return dots.value.map(d => {
    const text = `${d.label}  ${fmtMetric(yv(d), yM.value)}`
    const w = text.length * CHAR_W
    const tries = [
      { x: d.x + R_PT + 5, y: d.y + 4, anchor: 'start', x0: d.x + R_PT + 3, y0: d.y - LINE_H / 2 },
      { x: d.x - R_PT - 5, y: d.y + 4, anchor: 'end', x0: d.x - R_PT - 7 - w, y0: d.y - LINE_H / 2 },
      { x: d.x, y: d.y - R_PT - 6, anchor: 'middle', x0: d.x - w / 2, y0: d.y - R_PT - 4 - LINE_H },
      { x: d.x, y: d.y + R_PT + 15, anchor: 'middle', x0: d.x - w / 2, y0: d.y + R_PT + 2 },
    ].map(c => ({ ...c, x1: c.x0 + w, y1: c.y0 + LINE_H }))
    const pick = tries.find(c => !hit(c)) ?? tries[0]
    boxes.push(pick)
    return { key: d.key, text, baseline: d.baseline, ...pick }
  })
})
const hasGroups = computed(() => arrows.value.length > 0)
// setups with no value on one of the two axes (e.g. runs from before a cost was recorded)
const missing = computed(() => props.points.length - shown.value.length)
const uid = Math.random().toString(36).slice(2, 8)  // ids unique per chart on the page
const headId = `ms-head-${uid}`, glowId = `ms-glow-${uid}`
// The better corner: always the top (y is drawn better-up), left or right as x says.
const corner = computed(() => ({ x: xM.value.higher_is_better ? W - R : L, y: T, right: xM.value.higher_is_better }))
</script>

<template>
  <div>
    <div class="mb-3">
      <p class="font-display text-xs font-semibold uppercase tracking-wider text-muted-foreground/85">
        {{ yM.label }} vs. {{ xM.label.toLowerCase() }}
      </p>
      <p class="text-muted-foreground/70 text-xs">
        better is up and {{ xM.higher_is_better ? 'right' : 'left' }}<template v-if="hasGroups"> · arrow: no memory → with memory</template>
        <template v-if="logUnit(xM) || logUnit(yM)"> · log scale</template>
        <template v-if="missing"> · {{ missing }} setup{{ missing === 1 ? '' : 's' }} not recorded here</template>
      </p>
    </div>
    <p v-if="!shown.length" class="text-muted-foreground/70 text-sm py-10 text-center">No setup has both numbers yet.</p>
    <svg v-else :viewBox="`0 0 ${W} ${H}`" class="w-full h-auto" role="img" :aria-label="`${yM.label} versus ${xM.label}`">
      <defs>
        <radialGradient :id="glowId" gradientUnits="userSpaceOnUse" :cx="corner.x" :cy="corner.y" :r="Math.max(PW, PH) * 0.75">
          <stop offset="0" stop-color="rgb(34 197 94)" stop-opacity="0.22" />
          <stop offset="1" stop-color="rgb(34 197 94)" stop-opacity="0" />
        </radialGradient>
        <marker :id="headId" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" class="fill-muted-foreground/60" />
        </marker>
      </defs>
      <rect :x="L" :y="T" :width="PW" :height="PH" :fill="`url(#${glowId})`" />
      <text :x="corner.right ? corner.x - 6 : corner.x + 6" :y="corner.y + 13" :text-anchor="corner.right ? 'end' : 'start'"
            font-size="10" font-weight="600" fill="rgb(74 222 128)">{{ corner.right ? 'better ↗' : '↖ better' }}</text>
      <g class="text-muted-foreground/50" font-size="10">
        <g v-for="t in yTicks" :key="'y' + t">
          <line :x1="L" :x2="W - R" :y1="sy(t)" :y2="sy(t)" stroke="currentColor" stroke-opacity="0.25" />
          <text :x="L - 8" :y="sy(t) + 4" text-anchor="end" fill="currentColor">{{ fmtMetric(t, yM) }}</text>
        </g>
        <g v-for="t in xTicks" :key="'x' + t">
          <line :x1="sx(t)" :x2="sx(t)" :y1="T" :y2="H - B" stroke="currentColor" stroke-opacity="0.25" />
          <text :x="sx(t)" :y="H - B + 18" text-anchor="middle" fill="currentColor">{{ fmtMetric(t, xM) }}</text>
        </g>
        <text :x="L + PW / 2" :y="H - 8" text-anchor="middle" fill="currentColor">{{ xM.label }}</text>
        <text :x="14" :y="T + PH / 2" text-anchor="middle" fill="currentColor" :transform="`rotate(-90 14 ${T + PH / 2})`">{{ yM.label }} ↑ better</text>
      </g>
      <line v-for="a in arrows" :key="a.key" :x1="a.x1" :y1="a.y1" :x2="a.x2" :y2="a.y2"
            class="stroke-muted-foreground/50" stroke-width="1" stroke-dasharray="4 3" :marker-end="`url(#${headId})`" />
      <g v-for="d in dots" :key="d.key">
        <title>{{ d.label }} · {{ yM.label }} {{ fmtMetric(yv(d), yM) }} · {{ xM.label }} {{ fmtMetric(xv(d), xM) }}{{ d.runs > 1 ? ` · mean of ${d.runs} runs` : '' }}</title>
        <circle :cx="d.x" :cy="d.y" :r="R_PT" :class="d.baseline ? 'fill-secondary stroke-muted-foreground/60' : 'fill-primary/20 stroke-primary'" stroke-width="1.5" />
        <image v-if="d.logo" :href="d.logo" :x="d.x - 6" :y="d.y - 6" width="12" height="12" />
      </g>
      <text v-for="l in labels" :key="'l' + l.key" :x="l.x" :y="l.y" :text-anchor="l.anchor" font-size="9.5"
            :class="l.baseline ? 'fill-muted-foreground' : 'fill-foreground'">{{ l.text }}</text>
    </svg>
  </div>
</template>
