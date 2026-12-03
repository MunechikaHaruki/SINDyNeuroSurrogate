<!--
  研究報告のスライド（../slide.svx）の結果の図。API（limits-by-current の h+n+c）から読んで、ビューアと同じ計算でスライド向けに描く。
  name で図を選ぶ：vram（gpu-memory の並列数ごとの 1 細胞あたりの VRAM）、if（定常電流の i-f カーブと、電流 1 点の膜電位と発火の時刻）、coef（学習した係数の表）、space（ゲート空間の 3D）、field（(V, z) 平面の dz/dt の左右）。
  図は小さい幅で描いて SVG ごと引き伸ばすので、文字もスライドの幅に合わせて大きくなる。
-->
<script lang="ts">
  import * as Plot from '@observablehq/plot';
  import type { Attachment } from 'svelte/attachments';
  import type { BenchReply } from '../../../../shared/api/bench.ts';
  import type { InputsReply } from '../../../../shared/api/inputs.ts';
  import type { GateSpace, ModelReply, RhsField } from '../../../../shared/api/model.ts';
  import { ask } from '../../lib/app/api.ts';
  import { lineChart, responseChart, spikeRowChart, type SpikeMark } from '../../lib/draw/charts.ts';
  import { PALETTE, SERIES } from '../../lib/draw/palette.ts';
  import { axis, PLOT_BASE, type Size } from '../../lib/draw/plot.ts';
  import { math } from '../../lib/draw/tex.ts';
  import { summaryValue } from '../../lib/draw/text.ts';
  import { rateCurves } from '../../runs/inputs/rate.ts';
  import { coefficientColor } from '../../runs/model/learned.svelte';
  import { coefficientTables, flatRows, gridEdges, symmetricLimit } from '../../runs/model/learned.ts';
  import Space3d from '../../runs/model/space3d.svelte';

  let { name }: { name: 'vram' | 'if' | 'coef' | 'space' | 'field' } = $props();

  /** 図にする実験とモデルと入力。 */
  const EXPERIMENT = 'limits-by-current';
  const MODEL = 'pca-sindy.h+n+c';
  const STEADY = 'traub19.soma-steady-in.soma-sub.soma';
  /** 膜電位を重ねて見せる、定常電流の掃引の点の値 [μA/cm²]。 */
  const SHOWN_CURRENT = 7.5;
  /** 列の名前 → スライドでの呼び名。 */
  const LABELS: Record<string, string> = { 'kam.h+n+c': 'KAM', 'pca-sindy.h+n+c': 'PCA + SINDy' };

  /** GPU の実測の実験。 */
  const GPU = 'gpu-memory';

  let bench = $state.raw<BenchReply | string>();
  let inputs = $state.raw<InputsReply | string>();
  let model = $state.raw<ModelReply | string>();
  $effect(() => {
    if (name === 'vram') {
      ask('bench', { experiment: GPU }).then(
        r => (bench = r),
        e => (bench = String(e)),
      );
    } else if (name === 'if') {
      ask('inputs', { experiment: EXPERIMENT, input: STEADY, models: Object.keys(LABELS) }).then(
        r => (inputs = r),
        e => (inputs = String(e)),
      );
    } else {
      ask('model', { experiment: EXPERIMENT, model: MODEL }).then(
        r => (model = r),
        e => (model = String(e)),
      );
    }
  });

  /** 図を幅 width・高さ height で描き、SVG を引き伸ばして置く（文字も同じ比で大きくなる）。 */
  function fitted(make: (size: Size) => Element, width: number, height: number): Attachment<HTMLElement> {
    return node => {
      const element = make({ width, height });
      const svgs = element.tagName.toLowerCase() === 'svg' ? [element] : [...element.querySelectorAll(':scope > svg')];
      for (const svg of svgs) {
        const w = Number(svg.getAttribute('width'));
        const h = Number(svg.getAttribute('height'));
        svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
        svg.removeAttribute('width');
        svg.removeAttribute('height');
        const style = (svg as SVGElement).style;
        style.width = `${(w / width) * 100}%`;
        style.height = 'auto';
        style.maxWidth = 'none';
        style.display = 'block';
      }
      node.replaceChildren(element);
    };
  }

  /** i-f カーブの線。元のモデルは実線、ほかは破線で、点も打つ。 */
  function rateChart(size: Size, r: InputsReply): Element {
    const curves = rateCurves(r);
    let top = 1;
    for (const c of curves) for (const p of c.points) top = Math.max(top, p.y);
    const traces = [];
    for (let i = 0; i < curves.length; i++) {
      const color = SERIES[i % SERIES.length];
      traces.push({ ...curves[i], color, dashed: i > 0 });
      traces.push({ ...curves[i], color, dots: true });
    }
    const values = r.input.values;
    return lineChart(size, {
      traces,
      xDomain: [values[0], values[values.length - 1]],
      yDomain: [0, top * 1.1],
      xLabel: `注入電流 (${r.input.unit})`,
      yLabel: '発火率 (Hz)',
      legend: false,
    });
  }

  /** 掃引の点 SHOWN_CURRENT の、元のモデルと列の膜電位を重ねた線（元は実線、列は破線。色は i-f カーブと同じ順）。 */
  function voltageChart(size: Size, r: InputsReply, k: number, labels: string[]): Element {
    const traces = [];
    for (const v of r.points[k].voltages) traces.push({ label: v.model ?? '元のモデル', points: v.points, dashed: v.model !== null });
    return responseChart(size, { traces, labels, xDomain: [0, r.input.duration], xLabel: '時間 (ms)', yLabel: 'V (mV)' });
  }

  /** 掃引の点 k の、元のモデルと列の発火の時刻の帯。 */
  function spikeChart(size: Size, r: InputsReply, k: number, labels: string[]): Element {
    const spikes: SpikeMark[] = [];
    const trains = [{ label: '元のモデル', times: r.spikes.original[k].times }];
    for (const c of r.columns) trains.push({ label: c.model, times: r.spikes.columns[c.model]?.[k]?.times ?? [] });
    for (const t of trains) for (let i = 0; i < t.times.length; i++) spikes.push({ label: t.label, index: i, t: t.times[i] });
    return spikeRowChart(size, { spikes, labels, xDomain: [0, r.input.duration] });
  }

  /** 棒の下に置く、モデルの短い呼び名。 */
  const SHORT: Record<string, string> = { 'kam.h+n+c': 'KAM', 'pca-sindy.h+n+c': 'SINDy' };
  /** 1 細胞あたりの VRAM の内訳。 */
  const STATE = '持ち越す状態';
  const KERNEL = 'カーネルのコードと定数';

  /** 並列数ごとに横へ並べ、その中にモデルの棒を立て、持ち越す状態とカーネルを積む（ビューアの bench の図と同じ形）。 */
  function vramChart({ width, height }: Size, r: BenchReply): Element {
    const bars = [];
    const totals = [];
    const order = [];
    for (const b of r.benches) {
      const model = b.model === null ? '元' : (SHORT[b.model] ?? b.model);
      order.push(model);
      for (const row of b.summary) {
        if (!row.perCell) continue;
        bars.push({ cells: row.cells, model, part: STATE, bytes: row.perCell.state });
        bars.push({ cells: row.cells, model, part: KERNEL, bytes: row.perCell.kernel });
        totals.push({ cells: row.cells, model, bytes: row.perCell.state + row.perCell.kernel });
      }
    }
    let top = 0;
    for (const t of totals) top = Math.max(top, t.bytes);
    return Plot.plot({
      ...PLOT_BASE,
      width,
      height,
      marginTop: 30,
      marginBottom: 30,
      fx: { axis: 'top', label: null, tickFormat: (n: number) => `${n.toLocaleString()} 細胞` },
      x: { axis: 'bottom', domain: order, label: null, tickSize: 0 },
      // 一番高い棒の上の数字が見出しにかからないように、上に余白を取る
      y: { ...axis('1 細胞あたりの VRAM (B)'), grid: true, domain: [0, top * 1.12] },
      color: { domain: [STATE, KERNEL], range: [SERIES[0], SERIES[1]] },
      marks: [Plot.barY(bars, { fx: 'cells', x: 'model', y: 'bytes', fill: 'part', order: [STATE, KERNEL] }), Plot.ruleY([0]),
        // 遠くからでも差が読めるように、棒の上に 1 細胞あたりの合計 [B] を書く
        Plot.text(totals, { fx: 'cells', x: 'model', y: 'bytes', text: (d: { bytes: number }) => Math.round(d.bytes).toLocaleString(), dy: -7, fontSize: 11 }),
      ],
    });
  }

  /** スライドでは潜在を z とだけ呼ぶ（潜在が 1 本なので）。ゲート空間の軸の名前を z に替える。 */
  function simpleSpace(space: GateSpace): GateSpace {
    const axes = [];
    for (const axis of space.axes) axes.push({ ...axis, latent: 'z' });
    return { ...space, axes };
  }

  /** (V, z) 平面の dz/dt の色の幅。左右とも学習器の値で決める（ビューアの図と同じ）。 */
  function fieldLimit(entry: RhsField['latents'][number]): number {
    return symmetricLimit(flatRows(entry.learned), 0.95);
  }

  /** (V, z) 平面の dz/dt を塗り、その 0 の線を黒い実線で引く。スライド用に凡例を外し、縦軸は z とだけ書く。 */
  function fieldPanel({ width, height }: Size, v: number[], entry: RhsField['latents'][number], source: 'learned' | 'original'): Element {
    const [x1, x2] = gridEdges(v);
    const [y1, y2] = gridEdges(entry.z);
    const shown = flatRows(source === 'learned' ? entry.learned : entry.original);
    const limit = fieldLimit(entry);
    const grid = { x1, x2, y1, y2, width: v.length, height: entry.z.length };
    return Plot.plot({
      ...PLOT_BASE,
      width,
      height,
      marginTop: 10,
      // 等高線は 0 の領域を閉じた多角形で描くので、格子の外枠に沿った辺も引く。表示を 1 マス内側に絞り、その辺を枠の外へ出す
      x: { domain: [v[1], v[v.length - 2]], ...axis('膜電位 V (mV)') },
      y: { domain: [entry.z[1], entry.z[entry.z.length - 2]], ...axis('z') },
      color: { type: 'linear', scheme: 'rdbu', domain: [-limit, limit], clamp: true },
      marks: [
        Plot.raster(shown, { ...grid, fill: Plot.identity, imageRendering: 'pixelated', clip: true }),
        Plot.contour(shown, { ...grid, thresholds: [0], stroke: PALETTE.ink, strokeWidth: 2, fill: 'none', clip: true }),
      ],
    });
  }

  /** 左右で共有する色の凡例を 1 つ、図の右に縦に置く（高さと上下の余白はヒートマップと同じ）。 */
  function fieldLegend({ width, height }: Size, entry: RhsField['latents'][number]): Element {
    const limit = fieldLimit(entry);
    return Plot.plot({
      ...PLOT_BASE,
      width,
      height,
      marginTop: 10,
      marginLeft: 0,
      marginRight: 40,
      x: { axis: null, domain: [0, 1] },
      y: { domain: [-limit, limit], axis: 'right', label: 'dz/dt', labelAnchor: 'center', labelArrow: 'none' },
      color: { type: 'linear', scheme: 'rdbu', domain: [-limit, limit] },
      marks: [Plot.raster({ x1: 0, x2: 1, y1: -limit, y2: limit, width: 1, height: 100, fill: (_x: number, y: number) => y })],
    });
  }
</script>

{#if name === 'vram'}
  {#if typeof bench === 'string'}
    <p>（図を読めない：{bench}）</p>
  {:else if bench}
    {@const r = bench}
    <div style="display: flex; gap: 2cqw; justify-content: center; font-size: 1.6cqw;">
      {#each [STATE, KERNEL] as part, i (part)}
        <span style="display: inline-flex; align-items: center; gap: 0.5cqw;"
          ><svg width="14" height="14" viewBox="0 0 14 14"><rect width="14" height="14" fill={SERIES[i]} /></svg>{part}</span
        >
      {/each}
    </div>
    <div {@attach fitted(size => vramChart(size, r), 470, 290)}></div>
  {:else}
    <p>（図を読んでいる）</p>
  {/if}
{:else if name === 'if'}
  {#if typeof inputs === 'string'}
    <p>（図を読めない：{inputs}）</p>
  {:else if inputs}
    {@const r = inputs}
    {@const k = r.input.values.indexOf(SHOWN_CURRENT)}
    {@const labels = ['元のモデル', ...r.columns.map(c => c.model)]}
    <div style="display: flex; gap: 2cqw; justify-content: center; font-size: 1.6cqw;">
      {#each labels as label, i (label)}
        <span style="display: inline-flex; align-items: center; gap: 0.5cqw;">
          <svg width="28" height="10" viewBox="0 0 28 10"><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES[i % SERIES.length]} stroke-width="3" stroke-dasharray={i > 0 ? '6 4' : undefined} /></svg>
          {LABELS[label] ?? label}
        </span>
      {/each}
    </div>
    <!-- 左の膜電位と右の i-f カーブを同じ縮尺で描くため、列の幅を描く幅に比例させる -->
    <div style="display: grid; grid-template-columns: 420fr 320fr; gap: 2cqw; font-size: 1.6cqw; text-align: center; align-items: start;">
      <div>
        <div {@attach fitted(size => spikeChart(size, r, k, labels), 420, 34)}></div>
        <div {@attach fitted(size => voltageChart(size, r, k, labels), 420, 140)}></div>
        {SHOWN_CURRENT} {r.input.unit} の発火の時刻と膜電位
      </div>
      <div><div {@attach fitted(size => rateChart(size, r), 320, 170)}></div>定常電流の強さと発火の頻度（soma だけの 1 区画）</div>
    </div>
  {:else}
    <p>（図を読んでいる）</p>
  {/if}
{:else if typeof model === 'string'}
  <p>（図を読めない：{model}）</p>
{:else if !model}
  <p>（図を読んでいる）</p>
{:else if model.learner}
  {@const r = model.learner}
  {#if name === 'coef' && r.rhs.kind === 'sindy'}
    {@const grid = coefficientTables(
      r.rhs.equations,
      r.gates.map(g => g.toLowerCase()),
    )}
    {@const paint = coefficientColor(Math.max(grid.limit, 1e-12))}
    {#each grid.tables as table (table.target)}
      <table style="font-size: 1.7cqw; border-collapse: collapse; margin: 0 auto;">
        <thead>
          <tr>
            <th></th>
            {#each table.columns as column (column)}<th style="padding: 0.4cqw 1cqw; font-weight: normal;">{@html math(column.replaceAll('z_{1}', 'z'))}</th>{/each}
          </tr>
        </thead>
        <tbody>
          {#each table.gates as gate, g (gate)}
            <tr>
              <th style="padding-right: 1cqw; font-weight: normal;">{@html math(gate)}</th>
              {#each table.values[g] as xi, i (i)}
                <td style="padding: 0.6cqw 1.2cqw; text-align: center; border: 2px solid white; background: {paint.fill(xi)}; color: {paint.ink(xi)};">{xi === 0 ? '' : summaryValue(xi)}</td>
              {/each}
            </tr>
          {/each}
        </tbody>
      </table>
    {/each}
  {:else if name === 'space'}
    <Space3d space={simpleSpace(r.space)} labels={r.gates.map(g => g.toLowerCase())} box="h-[30cqw]" small="text-[1.1cqw]" large="text-[1.3cqw]" />
  {:else if name === 'field' && r.field}
    {@const field = r.field}
    {#each field.latents as entry (entry.latent)}
      <div style="display: grid; grid-template-columns: 250fr 250fr 45fr; gap: 1.5cqw; width: 100%; margin: 0 auto; font-size: 1.9cqw; text-align: center; align-items: start;">
        <div><div {@attach fitted(size => fieldPanel(size, field.V, entry, 'learned'), 250, 190)}></div>SINDy が当てた {@html math('dz/dt')}</div>
        <div><div {@attach fitted(size => fieldPanel(size, field.V, entry, 'original'), 250, 190)}></div>元のゲートの式を軸へ射影した {@html math('dz/dt')}</div>
        <div {@attach fitted(size => fieldLegend(size, entry), 45, 190)}></div>
      </div>
    {/each}
  {/if}
{/if}
