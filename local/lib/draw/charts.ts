// 決まった形の図。余白、色、凡例をここで決め、図の側はデータと範囲とラベルだけを渡す。描くのは ./plot.ts の plot。
//
//   <div {@attach plot(size => lineChart(size, { traces, xDomain: [0, 1], xLabel: '時刻 t (s)', yLabel: 'v' }))}></div>
//
// 形が決まっていない図は Plot.plot を直接書き、地の書式は ./plot.ts の PLOT_BASE、補助線は guideMarks を使う。
import * as Plot from '@observablehq/plot';
import { axis, guideMarks, PLOT_BASE, PLOT_STYLE, type Guide, type Size } from './plot.ts';
import { PALETTE, SERIES } from './palette.ts';

type Point = { x: number; y: number };

/** 図の線 1 本。dashed は破線（置換系など）。 */
export type Trace = { label: string; points: Point[]; dashed?: boolean; color?: string };

/**
 * 折れ線。関数の曲線や時系列を並べて比べる。
 * 系列は実線で凡例に並ぶ（1 本なら凡例は出さず、置いた側の題に任せる。legend: false でも出さない）。系列に color と dash を渡せばその色と破線、
 * dots なら線で結ばず測った点だけを描く。桁の違う量は xScale・yScale を 'log' にする（値は正であること）。範囲の外は描かない。
 */
export function lineChart(
  { width, height }: Size,
  {
    traces,
    xDomain,
    yDomain,
    xLabel,
    yLabel,
    xScale = 'linear',
    yScale = 'linear',
    guides = [],
    legend,
    sideLabel = false,
  }: {
    traces: { label: string; points: Point[]; dashed?: boolean; color?: string; dash?: string; dots?: boolean }[];
    xDomain: [number, number];
    yDomain?: [number, number];
    xLabel: string;
    yLabel: string;
    xScale?: 'linear' | 'log';
    yScale?: 'linear' | 'log';
    guides?: Guide[];
    legend?: boolean;
    /** 縦軸の名前を、responseChart と同じく軸の横に縦書きで置く（既定は左上に横書き）。 */
    sideLabel?: boolean;
  },
): Element {
  const guide = guideMarks(guides, xDomain);
  return Plot.plot({
    ...PLOT_BASE,
    width: Math.max(280, width),
    height: height + guide.top,
    marginTop: 30 + guide.top,
    ariaLabel: `${xLabel}に対する${yLabel}`,
    x: { type: xScale, domain: xDomain, ...axis(xLabel), tickFormat: xScale === 'log' ? '~g' : undefined },
    y: {
      type: yScale,
      domain: yDomain,
      label: yLabel,
      labelArrow: 'none',
      ...(sideLabel ? { labelAnchor: 'center' as const, labelOffset: 50 } : {}),
      grid: true,
      tickFormat: yScale === 'log' ? '~g' : undefined,
    },
    // 凡例の色は線と同じにする（色を指定した線はその色、ほかは SERIES を順に）
    color: {
      domain: traces.map(t => t.label),
      range: traces.map((t, i) => t.color ?? SERIES[i % SERIES.length]),
      legend: legend ?? traces.length > 1,
    },
    marks: [
      ...traces.map(t =>
        t.dots
          ? Plot.dot(t.points, { x: 'x', y: 'y', fill: t.color ?? (() => t.label), r: 4, clip: true })
          : Plot.line(t.points, {
              x: 'x',
              y: 'y',
              stroke: t.color ?? (() => t.label),
              strokeWidth: 1.8,
              strokeDasharray: t.dash ?? (t.dashed ? '6 4' : undefined),
              clip: true,
            }),
      ),
      ...guide.marks,
    ],
  });
}

/** 横軸が時間でない線（相平面、軌跡、分布）。横軸の範囲は全部の線から決める。
 * 縦横の単位が同じ相平面は sameScale にする：縦横を同じ範囲（全部の線の x と y を合わせた幅）に取り、描画域を正方形にして縮尺をそろえる。 */
export function pathChart(size: Size, traces: Trace[], xLabel: string, yLabel: string, sameScale = false): Element {
  const xs = traces.flatMap(t => t.points.map(p => p.x));
  if (sameScale) {
    const values = traces.flatMap(t => t.points.flatMap(p => [p.x, p.y]));
    const low = Math.min(...values);
    const high = Math.max(...values);
    const pad = (high - low) * 0.05 || 1;
    const domain: [number, number] = [low - pad, high + pad];
    const width = Math.min(Math.max(280, size.width), 520);
    const square = width - PLOT_BASE.marginLeft - PLOT_BASE.marginRight;
    const height = square + PLOT_BASE.marginTop + PLOT_BASE.marginBottom;
    return lineChart({ width, height }, { traces, xDomain: domain, yDomain: domain, xLabel, yLabel });
  }
  const low = Math.min(...xs);
  const high = Math.max(...xs);
  return lineChart(size, { traces, xDomain: low < high ? [low, high] : [low - 1, low + 1], xLabel, yLabel });
}

/**
 * 刺激と応答の組の上段。入力（注入電流など）を低い図で描き、横軸の目盛りは持たない。真下に同じ xDomain の responseChart を置き、時間軸を共有する。
 * 余白の左右は PLOT_BASE のままなので、下段と横位置が揃う。縦軸の名前は上下の図がぶつからないよう、軸の左に縦書きで置く。
 */
export function stimulusChart(
  { width }: Size,
  {
    traces,
    xDomain,
    yDomain,
    yLabel,
    guides = [],
    height = 90,
  }: {
    traces: Trace[];
    xDomain: [number, number];
    yDomain?: [number, number];
    yLabel: string;
    guides?: Guide[];
    height?: number;
  },
): Element {
  const guide = guideMarks(guides, xDomain);
  return Plot.plot({
    ...PLOT_BASE,
    width: Math.max(280, width),
    height: height + guide.top,
    marginTop: 8 + guide.top,
    marginBottom: 4,
    ariaLabel: `時間に対する${yLabel}`,
    x: { domain: xDomain, axis: null },
    y: { domain: yDomain, label: yLabel, labelAnchor: 'center', labelArrow: 'none', labelOffset: 50, ticks: 2 },
    marks: [
      ...traces.map(t =>
        Plot.line(t.points, {
          x: 'x',
          y: 'y',
          stroke: PALETTE.neutral,
          strokeWidth: 1.5,
          strokeDasharray: t.dashed ? '6 4' : undefined,
          clip: true,
        }),
      ),
      ...guide.marks,
    ],
  });
}

/**
 * 刺激と応答の組の下段。応答（膜電位など）を描き、横軸の目盛りと名前を持つ。上段の stimulusChart の真下に詰めて置く。
 * 色は labels の順に SERIES（凡例は seriesLegend で組の上に一度だけ置く）、dashed の線は破線。線に color と dash を渡せばその色と破線で描く。guides の縦線は名前を書かずに線だけ引く（名前は上段が持つ）。
 */
export function responseChart(
  { width, height }: Size,
  {
    traces,
    labels,
    xDomain,
    yDomain,
    xLabel,
    yLabel,
    guides = [],
  }: {
    traces: (Trace & { color?: string; dash?: string })[];
    labels: string[];
    xDomain: [number, number];
    yDomain?: [number, number];
    xLabel: string;
    yLabel: string;
    guides?: Guide[];
  },
): Element {
  const lines: Plot.Markish[] = [];
  for (const g of guides) {
    const xs = (g.x ?? []).filter(v => v >= xDomain[0] && v <= xDomain[1]);
    if (xs.length > 0)
      lines.push(Plot.ruleX(xs, { stroke: PALETTE.neutral, strokeWidth: 1.2, strokeDasharray: '2 3' }));
  }
  return Plot.plot({
    ...PLOT_BASE,
    width: Math.max(280, width),
    height,
    marginTop: 6,
    ariaLabel: `${xLabel}に対する${yLabel}`,
    x: { domain: xDomain, ...axis(xLabel) },
    y: { domain: yDomain, label: yLabel, labelAnchor: 'center', labelArrow: 'none', labelOffset: 50, grid: true },
    color: { domain: labels, range: SERIES },
    marks: [
      ...lines,
      ...traces.map(t =>
        Plot.line(t.points, {
          x: 'x',
          y: 'y',
          stroke: t.color ?? (() => t.label),
          strokeWidth: 1.5,
          strokeDasharray: t.dash ?? (t.dashed ? '6 4' : undefined),
          clip: true,
        }),
      ),
    ],
  });
}

/** 発火の帯の 1 本。label は responseChart の線の名前（同じ色で描く）、index はその系列の中の発火の番号、t は発火の時刻。 */
export type SpikeMark = { label: string; index: number; t: number };

/**
 * 発火の帯。刺激と応答の組の応答の真下に置く 1 行のラスターで、系列を同じ行に重ね、発火ごとに短い縦線を打つ（色は labels の順に SERIES）。
 * 系列ごとに縦線を少しずらして重なっても見分けられるようにする。マウスに一番近い発火を太くし、onPick にその発火と図の中の横の位置 [px] を渡す（離れたら null）。吹き出しは置いた側が描く。
 */
export function spikeRowChart(
  { width }: Size,
  {
    spikes,
    labels,
    xDomain,
    onPick,
  }: {
    spikes: SpikeMark[];
    labels: string[];
    xDomain: [number, number];
    onPick?: (pick: { spike: SpikeMark; x: number } | null) => void;
  },
): Element {
  const shift = labels.length > 1 ? 0.3 / (labels.length - 1) : 0;
  const shown = spikes.filter(s => s.t >= xDomain[0] && s.t <= xDomain[1]);
  const top = (s: SpikeMark) => labels.indexOf(s.label) * shift;
  const bottom = (s: SpikeMark) => top(s) + 0.7;
  const chart = Plot.plot({
    ...PLOT_BASE,
    width: Math.max(280, width),
    height: 34,
    marginTop: 4,
    marginBottom: 4,
    ariaLabel: '発火の時刻',
    x: { domain: xDomain, axis: null },
    y: { domain: [1, 0], axis: null },
    color: { domain: labels, range: SERIES },
    marks: [
      Plot.frame({ stroke: PALETTE.neutral, strokeOpacity: 0.4 }),
      Plot.ruleX(shown, { x: 't', y1: top, y2: bottom, stroke: 'label', strokeWidth: 1.6 }),
      Plot.ruleX(shown, Plot.pointerX({ x: 't', y1: top, y2: bottom, stroke: 'label', strokeWidth: 4 })),
    ],
  });
  if (onPick) {
    const x = chart.scale('x')!;
    chart.addEventListener('input', () => {
      const spike = (chart as unknown as { value: SpikeMark | null }).value;
      onPick(spike ? { spike, x: x.apply(spike.t) as number } : null);
    });
  }
  return chart;
}

/** 線の名前の色の凡例（responseChart と同じ色の順）。刺激と応答の組の上に一度だけ置く。 */
export function seriesLegend(labels: string[]): Element {
  return Plot.legend({ color: { domain: labels, range: SERIES }, style: PLOT_STYLE }) as Element;
}

/** 線の全部の値の範囲に、上下 5 % の余白を足したもの。点や組を替えても縦軸を動かさないために、全部の線から決める。 */
export function valueExtent(traces: Trace[]): [number, number] {
  let low = Infinity;
  let high = -Infinity;
  for (const t of traces)
    for (const p of t.points) {
      low = Math.min(low, p.y);
      high = Math.max(high, p.y);
    }
  if (!Number.isFinite(low)) return [0, 1];
  const pad = (high - low) * 0.05 || 1;
  return [low - pad, high + pad];
}

