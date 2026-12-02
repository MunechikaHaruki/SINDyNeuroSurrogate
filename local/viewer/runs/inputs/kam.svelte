<!-- KAM の 1 組。共通の入力の部品（../inputs.svelte）が、詳しく見るモデルが KAM のときに置く。
  Kepler, Abbott & Marder 1992（https://doi.org/10.1007/BF00197717）の図 2 の形：元のモデルの膜電位と、群のゲートの等価電位 v_i = x̄_i⁻¹(x_i) を
  同じ mV の時間軸に重ね、置換系を回した ψ を破線で足す。v_i の線が重なれば、その群は 1 本の ψ にまとめてよい。
  隣に図 4 の形の (V, 電位) 平面：同じものを時刻を消した軌道と、ψ̇ = 0 の線 ψ = V。群ごとに 1 組。 -->
<script lang="ts">
  import type { Point, Window } from '../../../../shared/api/common.ts';
  import type { KamPair } from '../../../../shared/api/inputs.ts';
  import { lineChart, pathChart, type Trace } from '../../lib/draw/charts.ts';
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
      traces.push({ label: `v_${g.gate.toLowerCase()}`, points: g.potential, color: gateColor(g.gate, pair.order, SERIES) ?? PALETTE.ink });
    }
    if (group.psi) traces.push({ label: '置換系の ψ（破線）', points: group.psi, color: PALETTE.ink, dashed: true });
    return lineChart(size, { traces, xDomain: pair.zoom, xLabel: '時間 (ms)', yLabel: '電位 (mV)' });
  }

  /** 群 1 つの (V, 電位) の平面（原典の図 4 の形）：元のゲートの (V, v_i)（ゲートの色）、置換系の (V, ψ)（黒）、ψ̇ = 0 の線 ψ = V（灰の破線）。縦横は同じ縮尺。 */
  function phaseChart(size: Size, group: KamPair['groups'][number]): Element {
    const traces: Trace[] = [];
    for (const g of group.gates) {
      traces.push({ label: `(V, v_${g.gate.toLowerCase()})`, points: g.phase, color: gateColor(g.gate, pair.order, SERIES) ?? PALETTE.ink });
    }
    if (group.psiPhase) traces.push({ label: '置換系の (V, ψ)', points: group.psiPhase, color: PALETTE.ink });
    let low = Infinity;
    let high = -Infinity;
    for (const t of traces) {
      for (const p of t.points) {
        low = Math.min(low, p.x, p.y);
        high = Math.max(high, p.x, p.y);
      }
    }
    traces.push({ label: 'ψ̇ = 0（ψ = V）', points: [{ x: low, y: low }, { x: high, y: high }], color: PALETTE.neutral, dashed: true });
    return pathChart(size, traces, '膜電位 V (mV)', '電位 (mV)', true);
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
      <h4 class="font-mono">{group.latent} <small class="font-sans font-normal text-muted-foreground">式(10) の左辺 {summaryValue(group.criterion)}{group.psi ? '' : '。置換系はこの点で発散したので ψ は無い'}</small></h4>
      <div class="not-prose grid items-start gap-4 lg:grid-cols-[2fr_1fr]">
        <figure>
          <figcaption>時間変化 <small>原典の図 2 の形。選んだ時間の範囲</small></figcaption>
          <div {@attach plot(size => potentialChart(size, group))}></div>
        </figure>
        <figure>
          <figcaption>(V, 電位) 平面 <small>原典の図 4 の形。全区間</small></figcaption>
          <div {@attach plot(size => phaseChart(size, group))}></div>
        </figure>
      </div>
    {/each}
  {/if}
  {#snippet info()}
    <p>原典の図 2 と同じ描き方。ゲートの値 x_i を、その値が定常値になる膜電位（等価電位）v_i = x̄_i⁻¹(x_i) に直すと、膜電位と同じ mV の軸に並ぶ。速さの近いゲートは発火の間も同じ線をたどり、原典の HH では v_h と v_n がほぼ重なる。</p>
    <p>KAM はそろった線を 1 本の ψ にまとめる。破線は置換系を最初から回したときの ψ で、元のモデルの v_i の線に沿っていれば縮約が効いている。式(10) の左辺は静止状態で読んだゲートの速さのずれ。線がずれる区間は、この 1 つの数より詳しく、どこでまとめが崩れるかを示す。</p>
    <p>右の平面は原典の図 4 の形で、時刻を消して膜電位と電位の組を描く（全区間）。灰の破線 ψ = V は ψ̇ = 0 の線で、ゲートがどれも定常値 x̄_i(V) にあれば ψ は止まり、軌道はこの線に乗る。線から離れた所ほど、ゲートが膜電位に遅れている。原典は全体を (φ, ψ) の 2 変数に縮めたので V̇ = 0 の線も描けるが、ここでは群に入らなかった状態が元の式のまま残り、V̇ が平面の上で決まらないので描かない。</p>
    <p>等価電位は、学習器の decoder の曲線 x̄_i(ψ)（−120〜80 mV の格子）を逆に読んだもの。ゲートが飽和した所では、飽和し始める電位に寄る。</p>
  {/snippet}
</Card>
