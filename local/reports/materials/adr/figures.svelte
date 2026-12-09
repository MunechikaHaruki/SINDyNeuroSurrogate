<!-- svx の report adr（../adr.svx）が置く図。値は判断を決めたときの控え（./values.json）を読み、計算する機械には頼まない。speeds だけは元のモデルの式（../prior-work/traub.ts）からその場で計算する。
  name で図を選ぶ：compressors（群分けごとの PCA と AE の Γ）、training（細胞の形ごとの、学習データを変えた Γ）、groupings（細胞の形ごとの、h+n と h+n+c の Γ）、teacher（細胞の形ごとの、教師電流を変えた Γ）、currents（soma の単一区画で、入れる電流ごとの KAM と PCA + SINDy の Γ。h+n+c）、voltage（7 区画の膜電位）、speeds（ゲートの組ごとの、静止電位での速さのずれ）。 -->
<script lang="ts">
  import * as Plot from '@observablehq/plot';
  import { responseChart } from '../../../lib/draw/charts.ts';
  import { PALETTE } from '../../../lib/draw/palette.ts';
  import { axis, plot, PLOT_BASE } from '../../../lib/draw/plot.ts';
  import { equilibria, groupCriteria, type GateName } from '../prior-work/traub.ts';
  import values from './values.json';

  /** 描く図の名前（../adr.svx の Figures の name）。 */
  let { name }: { name: 'compressors' | 'training' | 'groupings' | 'teacher' | 'currents' | 'voltage' | 'speeds' } = $props();

  /** 点 1 つ。row は行、side は色で分ける二択のどちらか、panel は左右の図。gamma の null は発散。 */
  type Dot = { row: string; side: string; panel: string; gamma: number | null };
  /** 二択を行ごとに並べる図。sides は二択の名前（先が橙、後が緑）、panels は左右の図の名前（1 つなら分けない）。 */
  type Pairs = { dots: Dot[]; rows: string[]; sides: [string, string]; panels: string[] };

  const COLORS = [PALETTE.rust, PALETTE.green];
  /** 発散した点を置く横の位置（Γ の軸の左の外）。 */
  const DIVERGED = -0.2;

  const spikes = new Map(values.spikes.map(s => [s.shape, s.count]));
  /** 細胞の形の行の名前。元のモデルの発火の数を添える。 */
  const shapeRow = (shape: string) => `${shape}（${spikes.get(shape)} 発）`;
  const shapes = values.spikes.map(s => shapeRow(s.shape));

  /** PCA と AE。行は PCA の Γ の高い順で、発散は下。 */
  function compressors(): Pairs {
    const pca = values.compressors.filter(c => c.compressor === 'pca');
    const rows = pca.toSorted((a, b) => (b.gamma ?? -1) - (a.gamma ?? -1)).map(c => c.grouping);
    const dots = values.compressors.map(c => ({ row: c.grouping, side: c.compressor.toUpperCase(), panel: '', gamma: c.gamma }));
    return { dots, rows, sides: ['AE', 'PCA'], panels: [''] };
  }
  function training(): Pairs {
    const dots = values.training.map(t => ({ row: shapeRow(t.shape), side: t.source, panel: t.grouping, gamma: t.gamma }));
    return { dots, rows: shapes, sides: ['soma の単一区画', '19 区画の中の soma'], panels: ['h+n', 'h+n+c'] };
  }
  function groupings(): Pairs {
    const dots = values.groupings.map(g => ({ row: shapeRow(g.shape), side: g.grouping, panel: g.method, gamma: g.gamma }));
    return { dots, rows: shapes, sides: ['h+n+c', 'h+n'], panels: ['PCA + SINDy', 'KAM'] };
  }
  function teacher(): Pairs {
    const dots = values.teacher.map(t => ({ row: shapeRow(t.shape), side: t.teacher, panel: t.grouping, gamma: t.gamma }));
    return { dots, rows: shapes, sides: ['Kistler の揺らぐ電流', '基準の学習電流'], panels: ['h+n', 'h+n+c'] };
  }
  /** 電流ごとの KAM と PCA + SINDy。どちらも発火しない電流（gamma が null で発散でない）は比べられないので除く。 */
  function currents(): Pairs {
    const shown = values.currents.filter(c => c.gamma !== null || c.diverged);
    const dots = shown.map(c => ({ row: c.current, side: c.method, panel: '', gamma: c.gamma }));
    return { dots, rows: [...new Set(shown.map(c => c.current))], sides: ['KAM', 'PCA + SINDy'], panels: [''] };
  }
  const pairs = $derived(name === 'compressors' ? compressors() : name === 'training' ? training() : name === 'currents' ? currents() : name === 'teacher' ? teacher() : groupings());

  /** 左右の図 1 つ。行ごとに二択の点を線で結ぶ。発散は左の外に × で置く。 */
  function pairsChart({ dots, rows, sides }: Pairs, panel: string, width: number): Element {
    const shown = dots.filter(d => d.panel === panel);
    const at = (d: Dot) => d.gamma ?? DIVERGED;
    const color = (d: Dot) => COLORS[sides.indexOf(d.side)]!;
    const alive = shown.filter(d => d.gamma !== null);
    // 二択が両方発散した行では × が重なるので、上下にずらす
    const dead = (side: string) => shown.filter(d => d.gamma === null && d.side === side);
    return Plot.plot({
      ...PLOT_BASE,
      width: Math.max(280, width),
      height: 26 * rows.length + 70,
      marginLeft: Math.max(145, 13 * Math.max(...rows.map(r => r.length))),
      marginTop: shown.length > alive.length ? 30 : 8,
      ariaLabel: `${panel} の Γ`,
      x: { domain: [shown.length > alive.length ? DIVERGED - 0.05 : -0.05, 1.03], ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], ...axis('Γ（1 で発火が一致）'), grid: true },
      y: { type: 'point', domain: rows, label: null, padding: 0.5 },
      marks: [
        Plot.line(shown, { x: at, y: 'row', z: 'row', stroke: PALETTE.neutral, strokeWidth: 1.5, strokeOpacity: 0.6 }),
        Plot.dot(alive, { x: 'gamma', y: 'row', r: 5, fill: color, stroke: PALETTE.paper }),
        ...sides.map((side, i) => Plot.dot(dead(side), { x: at, y: 'row', dy: i === 0 ? -4 : 4, symbol: 'times', r: 4, stroke: color, strokeWidth: 2 })),
        ...(shown.length > alive.length ? [Plot.text(['発散'], { x: () => DIVERGED, frameAnchor: 'top', dy: -14, fill: PALETTE.subtle })] : []),
      ],
    });
  }

  /** 7 区画の soma の膜電位を、元のモデルと群分け 1 つで重ねる。 */
  function voltage(grouping: string, width: number): Element {
    const traces = values.voltage
      .filter(v => v.model === '元のモデル' || v.model === grouping)
      .map(v => ({
        label: v.model,
        points: (v.points as [number, number][]).map(([x, y]) => ({ x, y })),
        color: v.model === '元のモデル' ? PALETTE.ink : grouping === 'h+n' ? PALETTE.green : PALETTE.rust,
      }));
    return responseChart({ width, height: 170 }, { traces, labels: traces.map(t => t.label), xDomain: [0, 2000], yDomain: [-95, 25], xLabel: '時間 (ms)', yLabel: 'V (mV)' });
  }

  /** h・n・a・c から作れる組ごとの、入力が無いときの静止電位での速さのずれ（Kepler 1992 の式(10) の左辺の、組の中の最大）。saved は 1 本にまとめて減る状態の数で、その中で小さい順。 */
  function speedGaps(): { group: string; gap: number; saved: string }[] {
    const gates: GateName[] = ['h', 'n', 'a', 'c'];
    const rest = equilibria(0)[0]!;
    const gaps: { group: string; gap: number; saved: string }[] = [];
    for (let mask = 1; mask < 1 << gates.length; mask++) {
      const group = gates.filter((_, i) => mask & (1 << i));
      if (group.length > 1) gaps.push({ group: group.join('+'), gap: Math.max(...groupCriteria(group, rest).consistency), saved: `${group.length - 1} 本減る` });
    }
    return gaps.sort((a, b) => a.saved.localeCompare(b.saved) || a.gap - b.gap);
  }

  /** 速さのずれの横棒を、減る状態の数 saved の組だけで描く。比べている h+n と h+n+c だけ色を付ける。 */
  function speedsChart(width: number, saved: string): Element {
    const gaps = speedGaps().filter(g => g.saved === saved);
    const color = (g: { group: string }) => (g.group === 'h+n' ? PALETTE.green : g.group === 'h+n+c' ? PALETTE.rust : PALETTE.neutral);
    return Plot.plot({
      ...PLOT_BASE,
      width: Math.max(280, width),
      height: 22 * gaps.length + 50,
      marginLeft: 80,
      marginTop: 8,
      x: { domain: [0, 0.8], ...axis('速さのずれ（0 でそろう）'), grid: true },
      y: { domain: gaps.map(g => g.group), label: null },
      marks: [
        Plot.barX(gaps, { x: 'gap', y: 'group', fill: color, insetTop: 3, insetBottom: 3 }),
        Plot.text(gaps, { x: 'gap', y: 'group', text: g => g.gap.toFixed(2), dx: 6, textAnchor: 'start', fill: PALETTE.ink }),
      ],
    });
  }
</script>

{#if name === 'speeds'}
  {#each [...new Set(speedGaps().map(g => g.saved))] as saved (saved)}
    <p class="note"><b>{saved}</b></p>
    <div {@attach plot(({ width }) => speedsChart(width, saved))}></div>
  {/each}
{:else if name === 'voltage'}
  {#each ['h+n+c', 'h+n'] as grouping (grouping)}
    <p class="note"><b style:color={grouping === 'h+n' ? PALETTE.green : PALETTE.rust}>{grouping}</b>（黒は元のモデル）</p>
    <div {@attach plot(({ width }) => voltage(grouping, width))}></div>
  {/each}
{:else}
  <p class="note">
    {#each pairs.sides as side, i (side)}<span style:color={COLORS[i]} style:margin-right="1.2em">● {side}</span>{/each}
  </p>
  <div style:display="grid" style:grid-template-columns={`repeat(${pairs.panels.length}, minmax(0, 1fr))`}>
    {#each pairs.panels as panel (panel)}
      <div>
        {#if panel}<p class="note" style:margin="0 0 0 145px"><b>{panel}</b></p>{/if}
        <div {@attach plot(({ width }) => pairsChart(pairs, panel, width))}></div>
      </div>
    {/each}
  </div>
{/if}
