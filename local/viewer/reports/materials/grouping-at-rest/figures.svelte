<!-- svx の report grouping-at-rest（../grouping-at-rest.svx）が置く図。図の名前 name を受けて描く：定常 I-V 曲線と平衡点 steadyCurrent と、静止電位で ψ 群にできる組の式(10) の順位 criterion10。計算は prior-work の Traub（../prior-work/traub.ts）。 -->
<script lang="ts">
  import * as Plot from '@observablehq/plot';
  import { axis, plot, PLOT_BASE } from '../../../lib/draw/plot.ts';
  import { PALETTE } from '../../../lib/draw/palette.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';
  import { equilibria, groupCriteria, steadyCurrent, type GateName } from '../prior-work/traub.ts';

  /** 描く図の名前（../grouping-at-rest.svx の Figures の name）。 */
  let { name }: { name: string } = $props();

  const LABEL = '膜電位 V (mV)';
  /** 感度の符号がそろうゲートの二つの組。ψ 群はどちらか一方の中でだけ作れる。 */
  const SAME_SIGN: GateName[][] = [
    ['h', 'n', 'a', 'r', 'c'],
    ['m', 's', 'b'],
  ];

  /** I₀ = 0 の平衡点（左から静止電位、閾値、右の根）。 */
  const roots = equilibria(0);
  /** 定常 I-V 曲線を 0.5 mV ごとに。 */
  const curve = Array.from({ length: 259 }, (_, i) => -74.5 + i * 0.5).map(v => ({ x: v, y: steadyCurrent(v) }));
  const rootLines = { label: '平衡点', tone: 'accent' as const, x: roots };
  const zeroLine = { label: 'I₀ = 0', tone: 'accent' as const, y: [0] };

  /** 外部電流 I₀（µA/cm²）。静止電位はこの電流のもとの左の根。 */
  let current = $state(0);
  const rest = $derived(equilibria(current)[0]!);

  /** 2 つ以上のゲートの組すべて。 */
  function subsets(names: GateName[]): GateName[][] {
    const out: GateName[][] = [];
    for (let mask = 1; mask < 1 << names.length; mask++) {
      const group = names.filter((_, i) => mask & (1 << i));
      if (group.length >= 2) out.push(group);
    }
    return out;
  }
  /** ψ 群にできる組ごとの、静止電位での式(10) の左辺の最大。小さい順。 */
  const ranking = $derived(
    SAME_SIGN.flatMap(subsets)
      .map(group => ({ key: group.join(','), worst: Math.max(...groupCriteria(group, rest).consistency) }))
      .sort((p, q) => p.worst - q.worst),
  );

  /** 組ごとの式(10) の最大を、小さい順に横棒で並べる。 */
  function rankingChart(width: number): Element {
    return Plot.plot({
      ...PLOT_BASE,
      width: Math.max(280, width),
      height: 16 * ranking.length + 70,
      marginLeft: 70,
      marginRight: 44,
      x: { type: 'log', domain: [0.005, 1], ...axis('式(10) の左辺の最大'), grid: true, tickFormat: '~g' },
      y: { domain: ranking.map(r => r.key), label: null },
      marks: [
        Plot.ruleY(ranking, { y: 'key', x1: 0.005, x2: r => Math.max(r.worst, 0.005), stroke: PALETTE.neutral, strokeWidth: 3 }),
        Plot.text(ranking, { x: 'worst', y: 'key', text: r => r.worst.toPrecision(2), dx: 6, textAnchor: 'start', fill: PALETTE.ink, fontSize: 11 }),
      ],
    });
  }
</script>

{#if name === 'steadyCurrent'}
  <p class="note">I₀ = 0 の根：{roots.map(v => `${v.toFixed(1)} mV`).join('、')}</p>
  <div {@attach plot(size => lineChart(size, { traces: [{ label: '定常 I-V 曲線', points: curve }], xDomain: [-75, -25], yDomain: [-2, 2], xLabel: LABEL, yLabel: 'I_ss (µA/cm²)', guides: [rootLines, zeroLine] }))}></div>
{:else if name === 'criterion10'}
  <label class="control">
    <span>外部電流 I₀ (µA/cm²)<output>{(Math.round(current * 10) / 10 || 0).toFixed(1)}</output></span>
    <input type="range" bind:value={current} min={-1.2} max={0.6} step={0.1} />
  </label>
  <p class="note">静止電位 {rest.toFixed(1)} mV：最小は {ranking[0]!.key} の {ranking[0]!.worst.toPrecision(2)}、次は {ranking[1]!.key} の {ranking[1]!.worst.toPrecision(2)}。</p>
  <div {@attach plot(({ width }) => rankingChart(width))}></div>
{/if}
