<!-- 節の枠。実験のページの節 1 つを見出しと一緒に包む。id はページの中の飛び先（#<ページ>/<節の題>）。 -->
<script lang="ts">
  import type { Snippet } from 'svelte';

  let { id, label, children }: { id: string; label: string; children: Snippet } = $props();
</script>

<section id={`section-${id}`} class="flex flex-col gap-4">
  <h3>{label}</h3>
  {@render children()}
</section>
