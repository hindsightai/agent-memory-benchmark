<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { useHead } from '@unhead/vue'
import { fetchManifest } from '../api.js'
import { SECTIONS, sectionOf } from '../score.js'

import TopNav from '@/components/ui/top-nav.vue'
import PageBand from '@/components/ui/page-band.vue'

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

// Per section: its listed benchmarks that have a run of ours.
const sections = computed(() => SECTIONS.map(s => {
  const benchmarks = Object.entries(catalog.value.datasets ?? {})
    .filter(([name, d]) => sectionOf(d) === s.key && d.listed !== false && manifest.value.some(m => m.dataset === name))
    .map(([name, d]) => ({ name, displayName: d.display_name ?? name, description: d.description, runs: manifest.value.filter(m => m.dataset === name).length }))
  return { ...s, benchmarks }
}))
</script>

<template>
  <div class="min-h-screen bg-background">
    <TopNav />

    <PageBand title="Agent Memory Benchmark">
      An open, reproducible benchmark for agent memory. Memory looks different for each kind of agent,
      so results are split by the agent they serve, and every benchmark says what success means for it.
    </PageBand>

    <div class="max-w-[1120px] mx-auto px-6 py-14">
      <div class="grid grid-cols-1 md:grid-cols-2 gap-x-12 gap-y-14">
        <section v-for="s in sections" :key="s.key" class="flex flex-col">
          <p class="eyebrow mb-2">{{ s.key === 'knowledge' ? 'Search' : 'Agents' }}</p>
          <h2 class="font-display text-[22px] font-bold tracking-tight text-foreground leading-snug">
            {{ s.key === 'knowledge' ? 'Knowledge' : s.label + ' agents' }}
          </h2>
          <p class="text-[15px] text-muted-foreground leading-relaxed mt-2">{{ s.who }}</p>

          <ul class="mt-5 border-t border-border">
            <li v-for="b in s.benchmarks" :key="b.name">
              <button @click="router.push(`/dataset/${encodeURIComponent(b.name)}`)"
                      class="w-full flex items-center justify-between gap-4 py-3 border-b border-border text-left group">
                <span class="min-w-0">
                  <span class="block text-[15px] font-medium text-foreground group-hover:text-primary transition-colors">{{ b.displayName }}</span>
                  <span class="block text-xs text-muted-foreground truncate">{{ b.description }}</span>
                </span>
                <span class="text-xs text-muted-foreground shrink-0">{{ b.runs }} run{{ b.runs === 1 ? '' : 's' }} →</span>
              </button>
            </li>
            <li v-if="!s.benchmarks.length" class="py-3 border-b border-border text-sm text-muted-foreground">
              No benchmark yet.<template v-if="s.key === 'background'"> One built around ticket triage is in progress.</template>
            </li>
          </ul>

          <button @click="router.push('/s/' + s.key)"
                  class="mt-5 w-full rounded-md bg-gradient-to-r from-orange-600 to-amber-500 text-white font-display font-semibold text-sm py-2.5 hover:opacity-90 transition-opacity">
            {{ s.key === 'knowledge' ? 'All knowledge results' : `All ${s.label.toLowerCase()} results` }} →
          </button>
        </section>
      </div>
    </div>

    <footer class="border-t border-border">
      <div class="max-w-[1120px] mx-auto px-6 py-8 flex flex-wrap items-center justify-between gap-4 text-sm text-muted-foreground">
        <span>Open source: datasets, prompts and scoring are all public.</span>
        <a href="https://github.com/vectorize-io/agent-memory-benchmark" target="_blank" rel="noopener"
           class="hover:text-foreground transition-colors">Add your memory system on GitHub →</a>
      </div>
    </footer>
  </div>
</template>
