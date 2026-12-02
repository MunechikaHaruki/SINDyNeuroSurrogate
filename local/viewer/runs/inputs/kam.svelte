<!-- KAM の 1 組。共通の入力の部品（../inputs.svelte）が、詳しく見るモデルが KAM のときに置く。
  Kepler, Abbott & Marder 1992（https://doi.org/10.1007/BF00197717）の図 2 の形：元のモデルの膜電位と、群のゲートの等価電位 v_i = x̄_i⁻¹(x_i) を
  同じ mV の時間軸に重ね、置換系を回した ψ を破線で足す。群ごとに 1 枚。v_i の線が重なれば、その群は 1 本の ψ にまとめてよい。 -->
<script lang="ts">
  import type { KamPair, Point, Window } from '../../../../shared/api.ts';
  import { lineChart } from '../../lib/draw/charts.ts';
  import { gateColor, PALETTE, SERIES } from '../../lib/draw/palette.ts';
  import { plot, type Size } from '../../lib/draw/plot.ts';
  import Card from '../../lib/draw/Card.svelte';
  import { summaryValue } from '../../lib/draw/text.ts';
  import Zoom from './zoom.svelte';

  let {
    pair,
    scope,
    duration,
    onZoom,
    comp,
    targets,
  }: {
    pair: KamPair;
    /** 見出しの、モデル・区画・掃引の点。 */
    scope: string;
    /** 入力の長さ [ms]。 */
    duration: number;
    onZoom: (zoom: Window) => void;
    /** 比べる区画と、置き換えた区画。 */
    comp: string;
    targets: string[];
  } = $props();

  /** 群 1 つの図：膜電位（灰）、群のゲートの等価電位（ゲートの色）、置換系の ψ（黒の破線）。 */
  function potentialChart(size: Size, group: KamPair['groups'][number]): Element {
    const traces: { label: string; points: Point[]; color: string; dashed?: boolean }[] = [{ label: '膜電位 V', points: pair.voltage, color: PALETTE.neutral }];
    for (const g of group.gates) {
      traces.push({ label: `v_${g.gate.toLowerCase()}（α ${summaryValue(g.weight)}）`, points: g.potential, color: gateColor(g.gate, pair.order, SERIES) ?? PALETTE.ink });
    }
    if (group.psi) traces.push({ label: '置換系の ψ（破線）', points: group.psi, color: PALETTE.ink, dashed: true });
    return lineChart(size, { traces, xDomain: pair.zoom, xLabel: '時間 (ms)', yLabel: '電位 (mV)' });
  }
</script>

<Card kicker="1 組" title="等価電位" subtitle={scope}>
  {#snippet controls()}
    <Zoom zoom={pair.zoom} {duration} {onZoom} />
  {/snippet}
  {#if pair.groups.length === 0}
    <p class="note">{comp} は置き換えていないので、群は無い。上のカードの「区画」で置き換えた区画（{targets.join('・')}）を選ぶ。</p>
  {:else}
    <p class="!mt-0">群のゲートの線（v_i）が重なるほど、1 本の ψ にまとめても元の動きを保つ。</p>
    {#each pair.groups as group (group.latent)}
      <figure>
        <figcaption><span class="font-mono">{group.latent}</span> <small>式(10) の左辺 {summaryValue(group.criterion)}{group.psi ? '' : '。置換系はこの点で発散したので ψ は無い'}</small></figcaption>
        <div {@attach plot(size => potentialChart(size, group))}></div>
      </figure>
    {/each}
  {/if}
  {#snippet info()}
    <p>原典の図 2 と同じ描き方。ゲートの値 x_i を、その値が定常値になる膜電位（等価電位）v_i = x̄_i⁻¹(x_i) に直すと、膜電位と同じ mV の軸に並ぶ。速さの近いゲートは発火の間も同じ線をたどり、原典の HH では v_h と v_n がほぼ重なる。</p>
    <p>KAM はそろった線を 1 本の ψ にまとめる。破線は置換系を最初から回したときの ψ で、元のモデルの v_i の線に沿っていれば縮約が効いている。α は式(6) の重み（静止状態で読む）で、α の大きいゲートほど ψ を決める。式(10) の左辺は静止状態でのゲートの速さのずれ。線がずれる区間は、この 1 つの数より詳しく、どこでまとめが崩れるかを示す。</p>
    <p>等価電位は、学習器の decoder の曲線 x̄_i(ψ)（−120〜80 mV の格子）を逆に読んだもの。ゲートが飽和した所では、飽和し始める電位に寄る。</p>
  {/snippet}
</Card>
