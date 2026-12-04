<script setup>
import { useRouter } from 'vue-router'
import { SECTIONS } from '../../score.js'

// crumbs: [{ label, to? }]  — each renders as "/ label", clickable if `to` is set
// section: the section key the page belongs to, shown as the active link
defineProps({ crumbs: { type: Array, default: () => [] }, section: { type: String, default: null } })

const router = useRouter()
</script>

<template>
  <nav class="topnav shrink-0">
    <div class="px-6 h-16 flex items-center gap-2 min-w-0">
      <button @click="router.push('/')" class="flex items-center gap-2.5 shrink-0 mr-6 group">
        <img src="/favicon-180.png" alt="AMB" class="w-8 h-8 rounded-lg" />
        <span class="font-display font-bold text-stone-50 tracking-tight text-[15px] group-hover:text-orange-400 transition-colors">Agent Memory Benchmark</span>
      </button>
      <button v-for="s in SECTIONS" :key="s.key" @click="router.push('/s/' + s.key)"
              class="font-display text-sm font-semibold px-3 py-1.5 rounded-md transition-colors shrink-0"
              :class="section === s.key ? 'bg-orange-500/15 text-orange-400' : 'text-stone-300 hover:text-stone-50 hover:bg-white/5'">
        {{ s.label }}
      </button>
      <template v-for="(crumb, i) in crumbs" :key="i">
        <span class="text-stone-500 shrink-0 ml-1">/</span>
        <button v-if="crumb.to" @click="router.push(crumb.to)"
                class="text-stone-400 hover:text-stone-50 text-sm transition-colors truncate">
          {{ crumb.label }}
        </button>
        <span v-else class="font-medium text-stone-50 text-sm truncate">{{ crumb.label }}</span>
      </template>
      <div class="ml-auto flex items-center gap-4 shrink-0">
        <slot name="right" />
        <a href="https://github.com/vectorize-io/agent-memory-benchmark" target="_blank" rel="noopener"
           class="font-display text-sm font-semibold text-stone-300 hover:text-orange-400 transition-colors">GitHub ↗</a>
      </div>
    </div>
  </nav>
</template>
