<!-- svx の report prior-work（../prior-work.svx）の手法の図。figures.svelte が図の名前 name を渡し、その図（操作欄とグラフ）を描く。計算は隣の model.ts。 -->
<script lang="ts">
  import * as Plot from '@observablehq/plot';
  import { axis, plot, PLOT_BASE } from '../../lib/draw/plot.ts';
  import { PALETTE } from '../../lib/draw/palette.ts';
  import { lineChart } from '../../lib/draw/charts.ts';
  import { criterion10Rows, criterion11Curves, flatSummary, GATE_DOMAIN, ordered, rankGroups, RECOVERY_GATES, REST, restAt, sensitivityCurves, slopeCurves, speedCurves, steadyCurves, steadyIV, VOLTAGE_DOMAIN, VOLTAGE_GATES, VOLTAGE_LABEL, type GateName } from './model.ts';

  /** 描く図の名前（prior-work.svx の Figures の name）。 */
  let { name }: { name: string } = $props();

  const restLines = { label: '平衡点', tone: 'accent' as const, x: REST };
  const currentLine = { label: 'I₀ = 0', tone: 'accent' as const, y: [0] };
  const unitLine = { label: '1', tone: 'alert' as const, y: [1] };
  const zeroLine = { label: '0', tone: 'muted' as const, y: [0] };

  // ---- 式(10)：ψ 群にできる組の順位 ----
  const GATE_ORDER: GateName[] = [...RECOVERY_GATES, ...VOLTAGE_GATES];
  let current = $state(0);
  let chosen = $state<GateName[]>(['h', 'n']);
  const rest = $derived(restAt(current));
  const ranking = $derived(rankGroups(rest));
  const group = $derived(ordered(chosen, GATE_ORDER));
  const chosenKey = $derived(group.join(','));
  const rows = $derived(criterion10Rows(group, rest));
  const ranked = $derived(ranking.some(r => r.key === chosenKey));

  /** 組ごとの式(10)の最大を、小さい順に横棒で並べる。選んだ組を色で示す。 */
  function rankingChart(width: number): Element {
    const tone = (r: { key: string }) => (r.key === chosenKey ? PALETTE.rust : PALETTE.neutral);
    return Plot.plot({
      ...PLOT_BASE,
      width: Math.max(280, width),
      height: 16 * ranking.length + 70,
      marginLeft: 70,
      marginRight: 44,
      x: { type: 'log', domain: [0.005, 1], ...axis('式(10) の左辺の最大'), grid: true, tickFormat: '~g' },
      y: { domain: ranking.map(r => r.key), label: null },
      marks: [Plot.ruleY(ranking, { y: 'key', x1: 0.005, x2: r => Math.max(r.worst, 0.005), stroke: tone, strokeWidth: 3 }), Plot.text(ranking, { x: 'worst', y: 'key', text: r => r.worst.toPrecision(2), dx: 6, textAnchor: 'start', fill: PALETTE.ink, fontSize: 11 })],
    });
  }
</script>

{#if name === 'speed'}
  <div {@attach plot(size => lineChart(size, { traces: speedCurves(), xDomain: GATE_DOMAIN, xLabel: VOLTAGE_LABEL, yLabel: 'k (ms⁻¹)', yScale: 'log' }))}></div>
{:else if name === 'steady'}
  <div {@attach plot(size => lineChart(size, { traces: steadyCurves(), xDomain: GATE_DOMAIN, yDomain: [0, 1], xLabel: VOLTAGE_LABEL, yLabel: '定常値 x̄' }))}></div>
{:else if name === 'slope'}
  <p class="note">x̄′ = 0 となる範囲：{flatSummary()}</p>
  <div {@attach plot(size => lineChart(size, { traces: slopeCurves(), xDomain: GATE_DOMAIN, xLabel: VOLTAGE_LABEL, yLabel: 'x̄′ (mV⁻¹)', guides: [zeroLine] }))}></div>
{:else if name === 'sensitivity'}
  <div {@attach plot(size => lineChart(size, { traces: sensitivityCurves(), xDomain: VOLTAGE_DOMAIN, xLabel: VOLTAGE_LABEL, yLabel: 'D (mS/cm²)', guides: [restLines, zeroLine] }))}></div>
{:else if name === 'steadyCurrent'}
  <p class="note">I₀ = 0 の根：{REST.map(v => `${v.toFixed(1)} mV`).join('、')}</p>
  <figure>
    <figcaption>根のまわり <small>−75〜−25 mV、±2 µA/cm²</small></figcaption>
    <div {@attach plot(size => lineChart(size, { traces: [{ label: '定常 I-V 曲線', points: steadyIV() }], xDomain: [-75, -25], yDomain: [-2, 2], xLabel: VOLTAGE_LABEL, yLabel: 'I_ss (µA/cm²)', guides: [restLines, currentLine] }))}></div>
  </figure>
  <figure>
    <figcaption>全体 <small>−40 mV 付近に深い谷がある</small></figcaption>
    <div {@attach plot(size => lineChart(size, { traces: [{ label: '定常 I-V 曲線', points: steadyIV() }], xDomain: VOLTAGE_DOMAIN, yDomain: [-160, 40], xLabel: VOLTAGE_LABEL, yLabel: 'I_ss (µA/cm²)', guides: [restLines, currentLine] }))}></div>
  </figure>
{:else if name === 'criterion11'}
  <div {@attach plot(size => lineChart(size, { traces: criterion11Curves(), xDomain: VOLTAGE_DOMAIN, yDomain: [1e-5, 100], yScale: 'log', xLabel: VOLTAGE_LABEL, yLabel: '判定量', guides: [unitLine] }))}></div>
{:else if name === 'criterion10'}
  <label class="control">
    <span>外部電流 I₀ (µA/cm²)<output>{(Math.round(current * 10) / 10 || 0).toFixed(1)}</output></span>
    <input type="range" bind:value={current} min={-1.2} max={0.6} step={0.1} />
  </label>
  <fieldset class="control">
    <legend>ψ 群にまとめる組</legend>
    <div>
      {#each GATE_ORDER as gate (gate)}
        <label><input type="checkbox" value={gate} bind:group={chosen} />{gate}</label>
      {/each}
    </div>
  </fieldset>
  <p class="calculation">静止電位 {rest.toFixed(1)} mV：最小は {ranking[0]!.key} の {ranking[0]!.worst.toPrecision(2)}、次は {ranking[1]!.key} の {ranking[1]!.worst.toPrecision(2)}</p>
  <div {@attach plot(({ width }) => rankingChart(width))}></div>
  {#if rows}
    {#if !ranked}<p class="note">選んだ組は感度の符号がそろわないので ψ 群にできない。</p>{/if}
    <table>
      <thead><tr><th>ゲート</th><th>判定量</th><th>重み α</th><th>D (mS/cm²)</th><th>k (ms⁻¹)</th></tr></thead>
      <tbody>
        {#each rows as r (r.name)}
          <tr><td>{r.name}</td><td>{r.consistency.toPrecision(3)}</td><td>{r.weight.toPrecision(3)}</td><td>{r.d.toPrecision(3)}</td><td>{r.k.toPrecision(3)}</td></tr>
        {/each}
      </tbody>
    </table>
  {:else}
    <p class="note">ゲートを 2 つ以上選ぶと、その組の重みと速さを表にする。</p>
  {/if}
  <p class="reading">I₀ を動かしても最小は h と n の組で、ほかの組は 0.16 を下回らない。</p>
{/if}
