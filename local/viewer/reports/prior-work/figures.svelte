<!-- svx の report prior-work（../prior-work.svx）が置く図。図の名前 name を受け、その場で計算する図を描く：Traub と KAM の式の図は kam.svelte、縮約との比較は comparison.svelte、足切りは screening.svelte。 -->
<script lang="ts">
  import Kam from './kam.svelte';
  import Comparison from './comparison.svelte';
  import Screening from './screening.svelte';

  let { name }: { name: string } = $props();

  const KAM = ['criterion10', 'criterion11', 'sensitivity', 'slope', 'speed', 'steady', 'steadyCurrent'];
  const COMPARISON = ['comparison', 'grouping', 'input', 'trajectory'];
</script>

{#if KAM.includes(name)}
  <Kam {name} />
{:else if COMPARISON.includes(name)}
  <Comparison {name} />
{:else if name === 'screening'}
  <Screening {name} />
{:else}
  <p class="panel caution">図 {name} は prior-work の図に無い</p>
{/if}
