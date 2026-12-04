<script setup>
// The pale header band every main page opens with: a small label, a big centered title, a line under it.
defineProps({ eyebrow: { type: String, default: null }, title: { type: String, required: true } })
</script>

<template>
  <section class="page-band">
    <div class="max-w-[1120px] mx-auto px-6 py-14 text-center">
      <p v-if="eyebrow" class="eyebrow mb-3">{{ eyebrow }}</p>
      <h1 class="page-title text-[44px] leading-[1.1]">{{ title }}</h1>
      <div class="page-band-sub text-[17px] leading-relaxed max-w-2xl mx-auto mt-4"><slot /></div>
    </div>
  </section>
</template>
