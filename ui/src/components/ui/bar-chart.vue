<script setup>
import { computed } from 'vue'

const props = defineProps({
  rows:       { type: Array,    required: true },   // [{ label, logo, value }]
  max:        { type: Number,   default: null },    // null = relative to row max; 1 = absolute (accuracy)
  format:     { type: Function, required: true },   // value => display string
  labelWidth:  { type: String,   default: 'w-24' },
  lowerBetter: { type: Boolean,  default: false },
})

const effectiveMax = computed(() =>
  props.max ?? (props.rows.reduce((m, r) => Math.max(m, r.value), 0) || 1)
)

const winnerValue = computed(() => {
  if (!props.rows.length) return null
  const vals = props.rows.map(r => r.value)
  return props.lowerBetter ? Math.min(...vals) : Math.max(...vals)
})
</script>

<template>
  <div class="space-y-2">
    <div v-for="row in rows" :key="row.label" class="flex items-center gap-2 min-w-0">
      <div :class="[labelWidth, 'shrink-0 flex items-center gap-1.5 justify-end min-w-0']">
        <img v-if="row.logo" :src="row.logo"
             class="w-3 h-3 rounded object-contain shrink-0"
             @error="$event.target.style.display='none'" />
        <span class="text-xs truncate" :class="row.value === winnerValue ? 'text-foreground font-medium' : 'text-muted-foreground'" :title="row.label">{{ row.label }}</span>
      </div>
      <div class="chart-track flex-1">
        <div class="chart-bar" :class="{ 'chart-bar-lead': row.value === winnerValue }" :style="{ width: (row.value / effectiveMax * 100) + '%' }"></div>
      </div>
      <span class="chart-val-out" :class="{ 'chart-winner': row.value === winnerValue }">{{ format(row.value) }}</span>
    </div>
  </div>
</template>
