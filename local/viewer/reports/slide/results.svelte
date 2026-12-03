<!--
  研究報告のスライド（../slide.svx）の結果の図。API（limits-by-current の h+n+c）から読んで、ビューアと同じ計算でスライド向けに描く。
  name で図を選ぶ：if（定常電流の i-f カーブ）、coef（学習した係数の表）、space（ゲート空間の 3D）、field（(V, z) 平面の dz/dt の左右）。
  図は小さい幅で描いて SVG ごと引き伸ばすので、文字もスライドの幅に合わせて大きくなる。
-->
<script lang="ts">
  import type { Attachment } from 'svelte/attachments';
  import type { InputsReply } from '../../../../shared/api/inputs.ts';
  import type { ModelReply } from '../../../../shared/api/model.ts';
  import { ask } from '../../lib/app/api.ts';
  import { lineChart } from '../../lib/draw/charts.ts';
  import { SERIES } from '../../lib/draw/palette.ts';
  import type { Size } from '../../lib/draw/plot.ts';
  import { math } from '../../lib/draw/tex.ts';
  import { summaryValue } from '../../lib/draw/text.ts';
  import { rateCurves } from '../../runs/inputs/rate.ts';
  import { coefficientColor, fieldChart } from '../../runs/model/learned.svelte';
  import { coefficientTables } from '../../runs/model/learned.ts';
  import Space3d from '../../runs/model/space3d.svelte';

  let { name }: { name: 'if' | 'coef' | 'space' | 'field' } = $props();

  /** 図にする実験とモデルと入力。 */
  const EXPERIMENT = 'limits-by-current';
  const MODEL = 'pca-sindy.h+n+c';
  const STEADY = 'traub19.soma-steady-in.soma-sub.soma';
  /** 列の名前 → スライドでの呼び名。 */
  const LABELS: Record<string, string> = { 'kam.h+n+c': 'KAM', 'pca-sindy.h+n+c': 'PCA + SINDy' };

  let inputs = $state.raw<InputsReply | string>();
  let model = $state.raw<ModelReply | string>();
  $effect(() => {
    if (name === 'if') {
      ask('inputs', { experiment: EXPERIMENT, input: STEADY, models: Object.keys(LABELS), waves: false }).then(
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
</script>

{#if name === 'if'}
  {#if typeof inputs === 'string'}
    <p>（図を読めない：{inputs}）</p>
  {:else if inputs}
    {@const r = inputs}
    <div style="display: flex; gap: 2cqw; justify-content: center; font-size: 1.6cqw;">
      {#each rateCurves(r) as curve, i (curve.label)}
        <span style="display: inline-flex; align-items: center; gap: 0.5cqw;">
          <svg width="28" height="10" viewBox="0 0 28 10"><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES[i % SERIES.length]} stroke-width="3" stroke-dasharray={i > 0 ? '6 4' : undefined} /></svg>
          {LABELS[curve.label] ?? curve.label}
        </span>
      {/each}
    </div>
    <div {@attach fitted(size => rateChart(size, r), 380, 240)}></div>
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
            {#each table.columns as column (column)}<th style="padding: 0.4cqw 1cqw; font-weight: normal;">{@html math(column)}</th>{/each}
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
    <Space3d space={r.space} labels={r.gates.map(g => g.toLowerCase())} box="h-[30cqw]" small="text-[1.1cqw]" large="text-[1.3cqw]" />
  {:else if name === 'field' && r.field}
    {@const field = r.field}
    {#each field.latents as entry (entry.latent)}
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 4cqw; width: 80%; margin: 0 auto; font-size: 1.6cqw; text-align: center;">
        <div>SINDy が当てた {@html math("dz/dt")}<div {@attach fitted(size => fieldChart(size, field.V, entry, 'learned'), 300, 170)}></div></div>
        <div>元のゲートの式を軸へ射影した {@html math("dz/dt")}<div {@attach fitted(size => fieldChart(size, field.V, entry, 'original'), 300, 170)}></div></div>
      </div>
    {/each}
  {/if}
{/if}
