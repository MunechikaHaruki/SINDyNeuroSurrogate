<!-- svx の report prior-work（../prior-work.svx）が置く図。図の名前 name を受け、その場で計算する図を描く：Traub のゲートは gates.svelte、Traub で KAM を試す群分けと比較は comparison.svelte。 -->
<script lang="ts">
  import Gates from './gates.svelte';
  import Comparison from './comparison.svelte';

  let { name }: { name: string } = $props();
</script>

{#if name === 'speed' || name === 'steady'}
  <Gates {name} />
{:else if name === 'grouping' || name === 'comparison'}
  <Comparison {name} />
{:else}
  <p class="panel caution">図 {name} は prior-work の図に無い</p>
{/if}
