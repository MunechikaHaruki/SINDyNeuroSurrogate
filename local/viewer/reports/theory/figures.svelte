<!-- YAML の report theory（../theory.yaml）の図。ページ（../../lib/yaml-page.svelte）が図の名前 name を渡し、その場で計算する図を描く：Traub と KAM の式の図は kam.svelte、縮約との比較は comparison.svelte、足切りは screening.svelte、NEURO2026 で発表した形の 1 刻みは neuro2026.svelte。 -->
<script lang="ts">
  import Kam from './kam.svelte';
  import Comparison from './comparison.svelte';
  import Screening from './screening.svelte';
  import Neuro2026 from './neuro2026.svelte';

  let { name }: { name: string } = $props();

  const KAM = ['criterion10', 'criterion11', 'sensitivity', 'slope', 'speed', 'steady', 'steadyCurrent'];
  const COMPARISON = ['comparison', 'grouping', 'input', 'trajectory'];
  const NEURO2026 = ['step'];
</script>

{#if KAM.includes(name)}
  <Kam {name} />
{:else if COMPARISON.includes(name)}
  <Comparison {name} />
{:else if name === 'screening'}
  <Screening {name} />
{:else if NEURO2026.includes(name)}
  <Neuro2026 {name} />
{:else}
  <p class="panel caution">図 {name} は theory の図に無い</p>
{/if}
