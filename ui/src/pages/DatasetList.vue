<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { useHead } from '@unhead/vue'
import { fetchManifest } from '../api.js'
import { SECTIONS, sectionOf } from '../score.js'

import Card from '@/components/ui/card.vue'
import TopNav from '@/components/ui/top-nav.vue'

const DESCRIPTION = 'An open, reproducible leaderboard for agent memory, split by the kind of agent it serves: interaction, deep work, background and knowledge search.'
useHead({
  title: 'Agent Memory Benchmark — AMB',
  meta: [
    { name: 'description', content: DESCRIPTION },
    { property: 'og:title', content: 'Agent Memory Benchmark — AMB' },
    { property: 'og:description', content: DESCRIPTION },
    { property: 'og:url', content: 'https://agentmemorybenchmark.ai/' },
    { name: 'twitter:title', content: 'Agent Memory Benchmark — AMB' },
    { name: 'twitter:description', content: DESCRIPTION },
  ],
  link: [{ rel: 'canonical', href: 'https://agentmemorybenchmark.ai/' }],
})

const router   = useRouter()
const manifest = ref([])
const catalog  = ref({ datasets: {} })

onMounted(async () => {
  const [m, c] = await Promise.all([fetchManifest().catch(() => []), fetch('/api/catalog').then(r => r.json())])
  manifest.value = m; catalog.value = c
})

// Per section: the benchmarks that have a run of ours.
const sections = computed(() => SECTIONS.map(s => {
  const names = Object.entries(catalog.value.datasets ?? {})
    .filter(([name, d]) => sectionOf(d) === s.key && d.listed !== false && manifest.value.some(m => m.dataset === name))
    .map(([name]) => name)
  return { ...s, names }
}))
</script>

<template>
  <div class="min-h-screen bg-background">
    <TopNav />

    <div class="px-6 py-12 space-y-12">
      <section class="max-w-3xl">
        <h1 class="font-display text-3xl font-bold text-foreground tracking-tight mb-4">Agent Memory Benchmark</h1>
        <p class="text-base text-muted-foreground leading-relaxed">
          An open, reproducible benchmark for agent memory. Memory looks different for each kind of agent,
          so results are split by the agent they serve and never ranked across sections. Every benchmark
          defines its own measure of success.
          <a href="https://hindsight.vectorize.io/blog/2026/03/23/agent-memory-benchmark" target="_blank" rel="noopener"
             class="text-primary hover:text-primary/80 transition-colors whitespace-nowrap">Learn more →</a>
        </p>
      </section>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-5">
        <Card v-for="s in sections" :key="s.key" @click="router.push('/s/' + s.key)"
              class="p-6 flex flex-col gap-3 cursor-pointer hover:border-primary/30 hover:bg-secondary/30 transition-colors">
          <div class="flex items-baseline justify-between gap-2">
            <h2 class="font-display text-xl font-semibold text-foreground">{{ s.label }}<span v-if="s.key !== 'knowledge'" class="text-muted-foreground font-normal"> agents</span></h2>
            <span class="text-sm text-muted-foreground tabular-nums">{{ s.names.length }} benchmark{{ s.names.length !== 1 ? 's' : '' }}</span>
          </div>
          <p class="text-sm text-muted-foreground leading-relaxed">{{ s.who }}</p>
          <p class="text-sm text-muted-foreground/80">e.g. {{ s.examples.join(', ') }}</p>
          <div class="flex flex-wrap gap-1.5 mt-auto pt-3 border-t border-border/50">
            <span v-for="n in s.names" :key="n" class="text-xs px-2 py-0.5 rounded bg-secondary text-muted-foreground">{{ n }}</span>
            <span v-if="!s.names.length" class="text-xs text-muted-foreground/70">No benchmark yet</span>
          </div>
        </Card>
      </div>

      <a href="https://github.com/vectorize-io/agent-memory-benchmark" target="_blank" rel="noopener"
         class="block text-sm text-muted-foreground hover:text-foreground transition-colors">
        Want to add your memory system? Contribute on GitHub →
      </a>
    </div>
  </div>
</template>
