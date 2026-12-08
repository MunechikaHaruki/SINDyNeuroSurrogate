<!-- 比べのヒートマップ。行はモデル（比べのカード ../compare.svelte が出すと決めたものだけ）、列は実験の全部の系列 × 掃引の点、マスは Γ。値は比べの口の答えをそのまま描く。
  横軸は 2 段で、目盛りは掃引の値だけ、その下に系列ごとの見出しを一つ、系列の境目に縦線。描き方は RdBu・Γ の目安以上を太字・決まらないマスは灰・回していないマスは空で、
  Γ が faint より低いマスは薄く描く（行は消さない）。マスか行の名前を押すと onPick に系列とモデルを返し、列の見出し（マスの下の欄）を押すと onSeries に系列だけを返す。 -->
<script lang="ts">
  import * as Plot from '@observablehq/plot';
  import type { CompareModel, CompareReply } from '../../../../shared/api/compare.ts';
  import type { ExperimentView, Experiments } from '../../../../shared/api/experiments.ts';
  import { seriesTable } from '../../../lib/app/series.ts';
  import { PALETTE } from '../../../lib/draw/palette.ts';
  import { plot, PLOT_BASE, type Size } from '../../../lib/draw/plot.ts';

  let {
    view,
    reply,
    measures,
    rows,
    input,
    overlay,
    focused,
    faint,
    onPick,
    onSeries,
  }: {
    view: ExperimentView;
    reply: CompareReply;
    measures: Experiments['measures'];
    /** 出すモデル（宣言の順）。 */
    rows: CompareModel[];
    /** 選んでいる系列。 */
    input: string;
    /** 重ねているモデルと、詳しく見ているモデル。行の名前に印を付ける。 */
    overlay: string[];
    focused: string;
    /** この値より Γ が低いマスを薄く描く。 */
    faint: number;
    /** マスか行の名前を押したとき。系列とモデルを返す。 */
    onPick: (input: string, model: string) => void;
    /** 列の見出し（掃引の値か系列の見出し）を押したとき。系列だけを返す。 */
    onSeries: (input: string) => void;
  } = $props();

  /** 系列の見出し（入力どうしで違う欄だけ）。 */
  const trains = $derived(new Set(view.models.map(m => m.train).filter((t): t is string => t !== null)));
  const heads = $derived(seriesTable(view.inputs, trains).rows);

  /** 列：系列 × 掃引の点。key はマスの x、group は系列の見出し、tick は掃引の値（単発なら空）。 */
  const columns = $derived(
    reply.series.flatMap(s => {
      const head = heads.find(x => x.name === s.input);
      const kind = head ? head.cells.map(c => c.split(' ')[0]).join(' · ') : s.input;
      const group = `${head?.train ? '学習 · ' : ''}${kind}${s.param ? `（${s.param}${s.unit ? `, ${s.unit}` : ''}）` : ''}`;
      return s.points.map((point, k) => ({ input: s.input, key: `${s.input} · ${point}`, group, tick: s.param ? String(s.values[k]) : '', cells: Object.fromEntries(Object.entries(s.cells).map(([model, cells]) => [model, cells[k]])) }));
    }),
  );

  /** 系列のまとまり：見出しと、まとまりの真ん中の列。 */
  const groups = $derived.by(() => {
    const list: { input: string; group: string; mid: string }[] = [];
    for (const { input: name } of reply.series) {
      const cols = columns.filter(c => c.input === name);
      if (cols.length > 0) list.push({ input: name, group: cols[0]!.group, mid: cols[Math.floor((cols.length - 1) / 2)]!.key });
    }
    return list;
  });

  /** マス 1 つ。gamma は Γ（発散と決まらないときは null）。 */
  type Cell = { x: string; model: string; input: string; gamma: number | null; label: string; faded: number; selected: boolean };
  const cells = $derived.by(() => {
    const list: Cell[] = [];
    for (const model of ordered) {
      for (const col of columns) {
        const cell = col.cells[model];
        if (!cell) continue;
        const { gamma, diverged } = cell;
        const label = diverged ? '発散' : gamma === null ? '—' : gamma.toFixed(2);
        list.push({ x: col.key, model, input: col.input, gamma, label, faded: gamma !== null && gamma < faint ? 0.2 : 1, selected: col.input === input });
      }
    }
    return list;
  });

  /** モデルの減らす状態の数・群分け・仕方。 */
  const meta = $derived(Object.fromEntries(rows.map(m => [m.model, m])));
  /** 行の並び：減らす状態の数、群分け、宣言の順。 */
  const ordered = $derived([...rows].sort((a, b) => a.reduced - b.reduced || a.grouping.localeCompare(b.grouping)).map(m => m.model));
  /** 続く行のまとまり（key が同じ行）：最初の行と真ん中の行。 */
  function blocks(key: (m: string) => string): { label: string; first: string; mid: string }[] {
    const list: { label: string; first: string; mid: string }[] = [];
    let start = 0;
    for (let i = 1; i <= ordered.length; i++) {
      if (i < ordered.length && key(ordered[i]!) === key(ordered[start]!)) continue;
      list.push({ label: key(ordered[start]!), first: ordered[start]!, mid: ordered[start + Math.floor((i - 1 - start) / 2)]! });
      start = i;
    }
    return list;
  }

  /** 行の名前の頭の印：詳しく見ているモデルは ◉、重ねているモデルは ●。 */
  const prefix = (m: string) => (m === focused ? '◉ ' : overlay.includes(m) ? '● ' : '');

  /** ヒートマップを描く。 */
  function heatmap({ width }: Size): Element {
    if (ordered.length === 0) return Object.assign(document.createElement('p'), { className: 'note', textContent: '出すモデルが無い。' });
    const xs = columns.map(c => c.key);
    // 行の見出しは 3 段：左から減らす状態の数、群分け、仕方（目盛り）
    const methodWidth = 16 + 7 * Math.max(...ordered.map(m => meta[m]!.method.length + prefix(m).length));
    const groupingWidth = 16 + 7 * Math.max(...ordered.map(m => meta[m]!.grouping.length));
    const reducedWidth = 36;
    const labelWidth = methodWidth + groupingWidth + reducedWidth;
    const groupings = blocks(m => `${meta[m]!.reduced}|${meta[m]!.grouping}`);
    const reduceds = blocks(m => String(meta[m]!.reduced));
    const chartWidth = Math.min(Math.max(320, width), labelWidth + 10 + xs.length * 70);
    /** 列 1 本の幅 [px]。系列の境目の線を列の左端へ寄せる。 */
    const columnWidth = (chartWidth - labelWidth - PLOT_BASE.marginRight) / Math.max(1, xs.length);
    const rowHeight = ordered.length > 12 ? 20 : 28;
    const chart = Plot.plot({
      ...PLOT_BASE,
      width: chartWidth,
      height: PLOT_BASE.marginTop + ordered.length * rowHeight + 130,
      marginLeft: labelWidth,
      marginBottom: 130,
      x: { domain: xs, label: null, tickSize: 0, tickFormat: (x: string) => columns.find(c => c.key === x)?.tick ?? '' },
      y: { domain: ordered, label: null, tickFormat: (m: string) => prefix(m) + meta[m]!.method },
      color: { type: 'diverging', scheme: 'RdBu', domain: [-1, 1], pivot: 0, clamp: true, legend: true, label: 'Γ' },
      marks: [
        Plot.cell(cells, { x: 'x', y: 'model', fill: d => d.gamma ?? undefined, fillOpacity: 'faded', inset: 1, tip: true, title: d => `${d.model}\n${d.x}\nΓ ${d.label}` }),
        Plot.cell(
          cells.filter(d => d.gamma === null),
          { x: 'x', y: 'model', fill: PALETTE.line, fillOpacity: 'faded', inset: 1 },
        ),
        // 選んでいる系列の列を枠で囲む
        Plot.cell(
          cells.filter(d => d.selected),
          { x: 'x', y: 'model', stroke: PALETTE.ink, strokeWidth: 1, fill: 'none', inset: 0.5 },
        ),
        ...[false, true].map(bold =>
          Plot.text(
            cells.filter(d => (d.gamma !== null && d.gamma >= measures.gammaLine) === bold),
            { x: 'x', y: 'model', text: 'label', fontSize: 11, fontWeight: bold ? 'bold' : 'normal', fillOpacity: 'faded', fill: d => (d.gamma !== null && Math.abs(d.gamma) > 0.6 && d.faded === 1 ? 'white' : PALETTE.ink) },
          ),
        ),
        // 系列の見出し：まとまりの真ん中の列の下に、斜めに一つ
        Plot.text(groups, { x: 'mid', y: () => ordered.at(-1), dy: 34, text: 'group', rotate: -30, textAnchor: 'end', fontSize: 11, fill: PALETTE.ink }),
        // 行の見出しの 2 段目（群分け）と 1 段目（減らす状態の数）：まとまりの真ん中の行に一つ
        Plot.text(groupings, { x: () => xs[0], y: 'mid', dx: -columnWidth / 2 - methodWidth, text: d => d.label.split('|')[1], textAnchor: 'end', fontSize: 11, fill: PALETTE.ink }),
        Plot.text(reduceds, { x: () => xs[0], y: 'mid', dx: -columnWidth / 2 - methodWidth - groupingWidth, text: d => `${d.label} 個`, textAnchor: 'end', fontSize: 11, fontWeight: 'bold', fill: PALETTE.ink }),
        // 行の境目：群分けの境目は細く、減らす状態の数の境目は濃く、見出しの欄まで伸ばす
        Plot.ruleY(
          groupings.filter((_, i) => i > 0),
          { y: 'first', dy: -rowHeight / 2, stroke: PALETTE.ink, strokeOpacity: 0.15, insetLeft: -(methodWidth + groupingWidth) },
        ),
        Plot.ruleY(
          reduceds.filter((_, i) => i > 0),
          { y: 'first', dy: -rowHeight / 2, stroke: PALETTE.ink, strokeOpacity: 0.5, insetLeft: -labelWidth + 8 },
        ),
        // 系列の境目：まとまりの最初の列の左に縦線
        Plot.tickX(
          columns.filter((c, i) => i > 0 && columns[i - 1]!.input !== c.input),
          { x: 'key', dx: -columnWidth / 2, stroke: PALETTE.ink, strokeOpacity: 0.25, insetTop: -4, insetBottom: -4 },
        ),
      ],
    });
    const ticks = () => [...chart.querySelectorAll('[aria-label="y-axis tick label"] text')];
    ticks().forEach(t => ((t as SVGElement).style.cursor = 'pointer'));
    chart.addEventListener('click', event => {
      const tick = (event.target as Element).closest('[aria-label="y-axis tick label"] text');
      if (tick) {
        const model = ordered[ticks().indexOf(tick)];
        if (model) onPick(input, model);
        return;
      }
      // 列の見出しの欄（マスの下）を押したら、その列の系列だけを選ぶ
      // 凡例付きの図は <figure> に凡例と本体の <svg> が並ぶので、本体（最後の svg）を基準に測る
      const body = chart instanceof SVGSVGElement ? chart : ([...chart.querySelectorAll('svg')].at(-1) ?? chart);
      const box = body.getBoundingClientRect();
      const { clientX, clientY } = event as MouseEvent;
      const y = clientY - box.top;
      const plotBottom = PLOT_BASE.marginTop + ordered.length * rowHeight;
      if (y > plotBottom) {
        const i = Math.floor((clientX - box.left - labelWidth) / columnWidth);
        const col = columns[i];
        if (col) onSeries(col.input);
        return;
      }
      const picked = (chart as Element & { value?: Cell }).value;
      if (picked?.model) onPick(picked.input, picked.model);
    });
    // 列の見出しは押せる
    chart.querySelectorAll('[aria-label="x-axis tick label"] text, [aria-label="text"] text').forEach(t => {
      if ((t as SVGElement).getAttribute('transform')?.includes('rotate') || t.closest('[aria-label="x-axis tick label"]')) (t as SVGElement).style.cursor = 'pointer';
    });
    return chart;
  }
</script>

<div {@attach plot(size => heatmap(size))}></div>
