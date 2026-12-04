<script setup>
import { useRouter } from 'vue-router'
import { SECTIONS } from '../../score.js'

// crumbs: [{ label, to? }]  — each renders as "/ label", clickable if `to` is set
// section: the section key the page belongs to, highlighted in the section links
defineProps({ crumbs: { type: Array, default: () => [] }, section: { type: String, default: null } })

const router = useRouter()
</script>

<template>
  <nav class="topnav shrink-0">
    <div class="px-6 h-14 flex items-center gap-3 min-w-0">
      <button @click="router.push('/')"
              class="font-display font-semibold text-foreground tracking-tight hover:text-primary transition-colors text-sm shrink-0">
        Agent Memory Benchmark
      </button>
      <div class="flex items-center gap-1 ml-4 shrink-0">
        <button v-for="s in SECTIONS" :key="s.key" @click="router.push('/s/' + s.key)"
                class="text-sm px-2.5 py-1 rounded-md transition-colors"
                :class="section === s.key ? 'bg-secondary text-foreground font-semibold' : 'text-muted-foreground hover:text-foreground'">
          {{ s.label }}
        </button>
      </div>
      <template v-for="(crumb, i) in crumbs" :key="i">
        <span class="text-muted-foreground/70 shrink-0">/</span>
        <button v-if="crumb.to" @click="router.push(crumb.to)"
                class="text-muted-foreground hover:text-foreground text-sm transition-colors truncate">
          {{ crumb.label }}
        </button>
        <span v-else class="font-semibold text-foreground text-sm truncate">{{ crumb.label }}</span>
      </template>
      <div class="ml-auto flex items-center gap-4 shrink-0">
        <slot name="right" />
        <a href="https://github.com/vectorize-io/agent-memory-benchmark" target="_blank" rel="noopener"
           class="text-sm text-muted-foreground hover:text-foreground transition-colors">GitHub ↗</a>
      </div>
    </div>
  </nav>
</template>
