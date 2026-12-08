<!-- 1 組で選んだモデルの群のゲートを、元のモデルの run から群ごとに描く図。縮約の系統（KAM・学習した縮約）によらず、入力の部品（../inputs.svelte）が「元のモデルの波形」のカードの下に置く。
  群は実験の答えのモデルの groups、線は入力の答えの whole（元のモデルの波形）のゲート。区画を複数出しているときの「H（soma）」のような線もゲートの名前で拾う。時間の範囲はタブの範囲（domain）。 -->
<script lang="ts">
  import type { Line, Window } from '../../../../shared/api/common.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';
  import { plot } from '../../../lib/draw/plot.ts';

  let {
    model,
    groups,
    gates,
    domain,
  }: {
    /** 1 組で選んだモデルの名前。 */
    model: string;
    /** 群ごとのゲート（状態の名前の並び）。 */
    groups: string[][];
    /** 元のモデルの波形のゲートの線。 */
    gates: Line[];
    /** 図の時間の範囲（タブの範囲）。 */
    domain: Window;
  } = $props();

  /** 線の名前からゲートの名前を取る（「H（soma）」→ H）。 */
  function gateOf(label: string): string {
    return label.split('（')[0] ?? label;
  }
</script>

{#each groups as group (group.join('+'))}
  {@const traces = gates.filter(g => group.includes(gateOf(g.label)))}
  <figure>
    <figcaption>群 {group.map(g => g.toLowerCase()).join('+')} のゲート <small>{model} が 1 つにまとめるゲート</small></figcaption>
    {#if traces.length > 0}
      <div {@attach plot(size => lineChart(size, { traces, xDomain: domain, xLabel: '時間 (ms)', yLabel: 'ゲート' }))}></div>
    {:else}
      <p class="note">選んだ区画にこの群のゲートが無い。</p>
    {/if}
  </figure>
{/each}
