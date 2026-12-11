<!--
  研究報告のスライド（../slide.svx）の結果の図。API（limits-by-current の h+n+c）から読んで、ビューアと同じ計算でスライド向けに描く。
  name で図を選ぶ：vram（gpu-memory の並列数ごとの 1 細胞あたりの VRAM）、if（過分極から脱分極への切り替えと、定常電流の電流 1 点の膜電位と i-f カーブ）、
  tests（テスト電流の Kistler の揺らぐ電流と準周期の電流への応答）、net と closure（closure-by-net の区画を増やした 2 つの形の応答と、張り付き・Γ・発火の数の表。closure は補正を足したモデルも並べる）、coef（学習した係数の表）、space（ゲート空間の 3D）、field（(V, z) 平面の dz/dt の左右）。
  図は小さい幅で描いて SVG ごと引き伸ばすので、文字もスライドの幅に合わせて大きくなる。
-->
<script lang="ts">
  import * as Plot from '@observablehq/plot';
  import type { Snippet } from 'svelte';
  import type { Attachment } from 'svelte/attachments';
  import type { BenchReply } from '../../../shared/api/bench.ts';
  import type { InputsReply, SpikeTrain } from '../../../shared/api/inputs.ts';
  import type { GateSpace, ModelReply, RhsField } from '../../../shared/api/model.ts';
  import { ask } from '../../lib/app/api.ts';
  import { lineChart, responseChart, stimulusChart } from '../../lib/draw/charts.ts';
  import { PALETTE, SERIES } from '../../lib/draw/palette.ts';
  import { axis, PLOT_BASE, type Size } from '../../lib/draw/plot.ts';
  import { math } from '../../lib/draw/tex.ts';
  import { summaryValue } from '../../lib/draw/text.ts';
  import { rateCurves } from '../../lib/draw/rate.ts';
  import { coefficientColor, coefficientTables, flatRows, gridEdges, symmetricLimit, type CoefficientTable } from '../../lib/draw/learned.ts';
  import Space3d from '../../lib/draw/space3d.svelte';
  import Cell from './cell.svelte';

  /** children は図に添える文（if だけが切り替えの図の下に置く）。stacked は field の 2 枚を縦に積む（左に別の図を置くとき）。 */
  let { name, children, stacked = false }: { name: 'vram' | 'if' | 'tests' | 'net' | 'closure' | 'coef' | 'space' | 'field'; children?: Snippet; stacked?: boolean } = $props();

  /** 図にする実験とモデルと入力。 */
  const EXPERIMENT = 'limits-by-current';
  const MODEL = 'pca-sindy.h+n+c';
  const STEADY = 'traub19.soma-steady-in.soma-sub.soma';
  /** 膜電位を重ねて見せる、定常電流の掃引の点の値 [μA/cm²]。 */
  const SHOWN_CURRENT = 7.5;
  /** 列の名前 → スライドでの呼び名。 */
  const LABELS: Record<string, string> = { 'kam.h+n+c': 'KAM', 'pca-sindy.h+n+c': 'PCA + SINDy' };

  /** 定常電流の膜電位を描く範囲 [ms]（1 発ごとのずれが見えればよい）。 */
  const STEADY_WINDOW: [number, number] = [0, 100];
  /** 定常電流のページに添える、Kepler 1992 の図5 の過分極から脱分極への切り替えと、描く範囲 [ms]。 */
  const SWITCH = 'traub19.soma-switch.after=5.before=-6.67.duration=70.hold=10.silence_duration=10-in.soma-sub.soma';
  const SWITCH_WINDOW: [number, number] = [10, 45];
  /** テスト電流：Kistler 1997 の揺らぐ電流（σ の掃引の点 KISTLER_SIGMA）と、Kepler 1992 の図8 の準周期の電流。 */
  const KISTLER = 'traub19.soma-kistler.duration=2000.mean=0.seed=0.silence_duration=10-in.soma-sub.soma';
  const KISTLER_SIGMA = 20;
  const QUASI = 'traub19.soma-quasi.amplitude=5.duration=520.mean=5.period=80.silence_duration=10-in.soma-sub.soma';
  /** 電流の図の上に添える式（研究コードの currents.py の定義どおり。準周期の式は原典に無く、図8 に似せて組んだもの）。 */
  const KISTLER_FORMULA = String.raw`I(t_k) \overset{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2),\ \sigma = 20,\ t_k = 2k\ \mathrm{ms}`;
  const QUASI_FORMULA = String.raw`I(t) = 5 + \tfrac{5}{1.5}\left[\sin\tfrac{2\pi t}{80} + \tfrac{1}{2}\sin\tfrac{2\sqrt{2}\,\pi t}{80}\right]`;
  /** 2000 ms の揺らぐ電流のうち、膜電位を描く範囲 [ms]（Γ は全区間の値）。 */
  const KISTLER_WINDOW: [number, number] = [0, 520];
  /** テスト電流のページで描く範囲 [ms]。初見で追える長さに絞る（Γ は全区間の値）。 */
  const TESTS_WINDOW: [number, number] = [0, 200];

  /** 区画を増やした図と補正の図で見せる、区画を増やした 2 つの形（入力、使った区画、置き換えた Na と DR を持つ 5 区画、呼び名）。
   * 電流はどちらも Kistler の揺らぐ電流（σ=20）の平均を 15 にずらしたもの（平均 0 では元のモデルがほとんど発火しない）を soma に入れる。補正と同じ入力なので、補正の実験から読む。 */
  const CLOSURE = 'closure-by-net';
  const KISTLER_15 = 'kistler.duration=2000.mean=15.seed=0.sigma=20.silence_duration=10';
  /** その電流で走らせる長さ [ms]。張り付きは、この長さに対する割合で見せる。 */
  const NET_DURATION = Number(/duration=(\d+)/.exec(KISTLER_15)![1]);
  const NA_DR = ['c05', 'c07', 'soma', 'c09', 'c11'];
  const NET_SHAPES = [
    { input: `traub19.c05+c06+c07+soma+c09+c10+c11-${KISTLER_15}-in.soma-sub.c05+c07+soma+c09+c11`, used: ['c05', 'c06', 'c07', 'soma', 'c09', 'c10', 'c11'], replaced: NA_DR, title: 'soma を挟む 7 区画' },
    { input: `traub19-${KISTLER_15}-in.soma-sub.c05+c07+soma+c09+c11`, used: undefined, replaced: NA_DR, title: '19 区画全部' },
  ];
  /** 補正の図で並べる列と呼び名（補正は 7 区画の細胞で学んだもの）。 */
  const CLOSURE_LABELS: Record<string, string> = {
    'kam.h+n+c': 'KAM',
    'pca-sindy.h+n+c': 'PCA + SINDy',
    'pca-closure-fit-traub19-soma.h+n+c': 'Galerkin + 補正',
  };
  /** 列の呼び名。 */
  const labelOf = (m: string) => LABELS[m] ?? CLOSURE_LABELS[m] ?? m;

  /** GPU の実測の実験。 */
  const GPU = 'gpu-memory';

  let bench = $state.raw<BenchReply | string>();
  /** name の図が読む入力の答え（頼んだ順）。 */
  let inputs = $state.raw<InputsReply[] | string>();
  let model = $state.raw<ModelReply | string>();
  /** net と closure で隠した線の名前（元のモデルは「元のモデル」、ほかはモデルの名前）。表の名前を押すと出し入れする。 */
  let hidden = $state<string[]>([]);
  const toggle = (label: string) => (hidden = hidden.includes(label) ? hidden.filter(h => h !== label) : [...hidden, label]);
  $effect(() => {
    if (name === 'vram') {
      ask('bench', { experiment: GPU }).then(
        r => (bench = r),
        e => (bench = String(e)),
      );
    } else if (name === 'if' || name === 'tests' || name === 'net' || name === 'closure') {
      Promise.all(inputRequests(name)).then(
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

  /** 図 name が読む入力を頼む（答えは頼んだ順に並ぶ）。 */
  function inputRequests(name: 'if' | 'tests' | 'net' | 'closure'): Promise<InputsReply>[] {
    const models = Object.keys(name === 'closure' ? CLOSURE_LABELS : LABELS);
    const out = [];
    if (name === 'if') {
      out.push(ask('inputs', { experiment: EXPERIMENT, input: STEADY, models }));
      out.push(ask('inputs', { experiment: EXPERIMENT, input: SWITCH, models, window: SWITCH_WINDOW }));
    } else if (name === 'tests') {
      out.push(ask('inputs', { experiment: EXPERIMENT, input: KISTLER, models, window: TESTS_WINDOW }));
      out.push(ask('inputs', { experiment: EXPERIMENT, input: QUASI, models, window: TESTS_WINDOW }));
    } else {
      for (const shape of NET_SHAPES) out.push(ask('inputs', { experiment: CLOSURE, input: shape.input, models, window: KISTLER_WINDOW }));
    }
    return out;
  }

  /** 線を描く時間の範囲：頼んだ範囲があればそれ、無ければ全区間。 */
  function shownWindow(r: InputsReply, window?: [number, number]): [number, number] {
    return window ?? [0, r.input.duration];
  }

  /** 掃引の点 k の注入電流（上段。横軸は下段の膜電位と揃える）。 */
  function currentChart(size: Size, r: InputsReply, k: number, window?: [number, number]): Element {
    const traces = [{ label: '注入電流', points: r.points[k].current }];
    return stimulusChart(size, { traces, xDomain: shownWindow(r, window), yLabel: 'I (μA/cm²)', height: size.height });
  }

  /** 係数の表の 1 行目（ゲート 1 本）の項を並べた dz/dt の式（2 行に折る）。表の数が式の係数だと分かるように、残りの行は ⋯ で略す。 */
  function equationTex(table: CoefficientTable): string {
    const gate = table.gates[0];
    const terms: string[] = [];
    for (let i = 0; i < table.columns.length; i++) {
      const xi = table.values[0][i];
      if (xi === 0) continue;
      const basis = table.columns[i].replaceAll('z_{1}', 'z').replace(/^(\\?[A-Za-z]+)/, `$1_{${gate}}`);
      const sign = xi < 0 ? '-' : terms.length === 0 ? '' : '+';
      terms.push(String.raw`${sign} ${summaryValue(Math.abs(xi))}\,${basis}`);
    }
    const half = Math.ceil(terms.length / 2);
    const first = terms.slice(0, half).join(' ');
    const second = terms.slice(half).join(' ');
    return String.raw`\begin{aligned}\frac{dz}{dt} &= ${first} \\ &\quad ${second} + \cdots\end{aligned}`;
  }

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
      sideLabel: true,
    });
  }

  /** 発火 1 本ごとの指標の表の行（元のモデルと列の順）。切り替えの入力 s の、脱分極へ切り替えてから最初の発火までの latency [ms] と、その山 [mV]（eFEL の peak_voltage）。 */
  function spikeRows(s: InputsReply): { label: string; latency: number | null; peak: number | null }[] {
    // 切り替えの時刻は、電流が初めて最大（脱分極の値）になった時刻
    const current = s.points[0]!.current;
    const high = Math.max(...current.map(p => p.y));
    const onset = current.find(p => p.y >= high)?.x ?? 0;
    const row = (label: string, train: SpikeTrain | undefined) => ({
      label,
      latency: train?.times[0] === undefined ? null : train.times[0] - onset,
      peak: train?.features['peak_voltage']?.[0] ?? null,
    });
    return [row('元のモデル', s.spikes.original[0]), ...s.columns.map(c => row(c.model, s.spikes.columns[c.model]?.[0]))];
  }

  /** 形 1 つの表の行（元のモデルと列の順）。張り付き [%]（−40 mV を越えたまま 5 ms より長く続いた時間の合計の、走らせた長さに対する割合）、Γ（元のモデルは無し）、発火の数。 */
  function netRows(r: InputsReply): { label: string; stuck: number; gamma: number | null; count: number }[] {
    const percent = (ms: number) => (100 * ms) / NET_DURATION;
    const first = r.crossings[r.columns[0]!.model]![0]!;
    const rows = [{ label: '元のモデル', stuck: percent(first.stuck[0]), gamma: null as number | null, count: first.count[0] }];
    for (const c of r.columns) {
      const x = r.crossings[c.model]![0]!;
      rows.push({ label: c.model, stuck: percent(x.stuck[1]), gamma: x.gamma?.value ?? null, count: x.count[1] });
    }
    return rows;
  }

  /** 掃引の点 SHOWN_CURRENT の、元のモデルと列の膜電位を重ねた線（元は実線、列は破線。色は i-f カーブと同じ順）。 */
  /** headroom は縦軸の上に足す余白の、線の幅に対する割合（右上に凡例の箱を重ねるとき、線が箱の下に収まるように）。 */
  /** skip に名前のある線は描かない（色は labels の順のまま）。 */
  function voltageChart(size: Size, r: InputsReply, k: number, labels: string[], window?: [number, number], headroom = 0, skip: string[] = []): Element {
    const traces = [];
    for (const v of r.points[k].voltages) if (!skip.includes(v.model ?? '元のモデル')) traces.push({ label: v.model ?? '元のモデル', points: v.points, dashed: v.model !== null });
    const xDomain = shownWindow(r, window);
    let yDomain: [number, number] | undefined;
    if (headroom > 0) {
      const ys = traces.flatMap(t => t.points.filter(p => p.x >= xDomain[0] && p.x <= xDomain[1]).map(p => p.y));
      const low = Math.min(...ys);
      const high = Math.max(...ys);
      yDomain = [low, high + (high - low) * headroom];
    }
    return responseChart(size, { traces, labels, xDomain, yDomain, xLabel: '時間 (ms)', yLabel: 'V (mV)' });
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
      marks: [
        Plot.barY(bars, { fx: 'cells', x: 'model', y: 'bytes', fill: 'part', order: [STATE, KERNEL] }),
        Plot.ruleY([0]),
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

  /** (V, z) 平面の dz/dt を塗り、その 0 の線（nullcline）を黒い破線で引く。スライド用に凡例を外し、縦軸は z とだけ書く。 */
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
      marks: [Plot.raster(shown, { ...grid, fill: Plot.identity, imageRendering: 'pixelated', clip: true }), Plot.contour(shown, { ...grid, thresholds: [0], stroke: PALETTE.ink, strokeWidth: 2, strokeDasharray: '6 4', fill: 'none', clip: true })],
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
    <div style="display: flex; gap: 2cqw; justify-content: center; font-size: 2.1cqw;">
      {#each [STATE, KERNEL] as part, i (part)}
        <span style="display: inline-flex; align-items: center; gap: 0.5cqw;"><svg width="14" height="14" viewBox="0 0 14 14"><rect width="14" height="14" fill={SERIES[i]} /></svg>{part}</span>
      {/each}
    </div>
    <div {@attach fitted(size => vramChart(size, r), 470, 290)}></div>
  {:else}
    <p>（図を読んでいる）</p>
  {/if}
{:else if name === 'if' || name === 'tests' || name === 'net' || name === 'closure'}
  {#if typeof inputs === 'string'}
    <p>（図を読めない：{inputs}）</p>
  {:else if inputs}
    {@const labels = ['元のモデル', ...inputs[0].columns.map(c => c.model)]}
    {#snippet swatch(i: number)}<svg width="28" height="10" viewBox="0 0 28 10"><line x1="0" y1="5" x2="28" y2="5" stroke={SERIES[i % SERIES.length]} stroke-width="3" stroke-dasharray={i > 0 ? '6 4' : undefined} /></svg>{/snippet}
    <!-- 凡例は上に置かず、tests は図ごとの右上の箱、if と net と closure は表の名前に線の見本を付けて兼ねる（下に一文を置く場所を空ける） -->
    {#if name === 'if'}
      {@const r = inputs[0]}
      {@const s = inputs[1]}
      {@const k = r.input.values.indexOf(SHOWN_CURRENT)}
      {@const rows = spikeRows(s)}
      <!-- 左は切り替えの立ち上がり、右は定常電流の続く発火。左右とも同じ幅で描き、同じ縮尺にする -->
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 3cqw; font-size: 2.1cqw; text-align: center; align-items: start;">
        <div>
          <div {@attach fitted(size => currentChart(size, s, 0, SWITCH_WINDOW), 360, 65)}></div>
          <div {@attach fitted(size => voltageChart(size, s, 0, labels, SWITCH_WINDOW), 360, 165)}></div>
          最初の発火（cf. Kepler et al. 1992 fig 5）
          <!-- 最初の発火の latency と山の高さ。列はモデルで、列の名前に線の見本を付けてこのページの凡例にする -->
          <table style="margin: 0.6cqw auto 0; border-collapse: collapse; font-size: 0.85em; line-height: 1.3;">
            <tbody>
              <tr>
                <th></th>
                {#each rows as row, i (row.label)}<th style="padding: 0 0.6cqw; font-weight: normal; white-space: nowrap;">{@render swatch(i)} {labelOf(row.label)}</th>{/each}
              </tr>
              <tr>
                <th style="padding: 0 0.8cqw; font-weight: normal; text-align: left;">latency (ms)</th>
                {#each rows as row (row.label)}<td style="padding: 0 0.8cqw;">{row.latency === null ? '—' : row.latency.toFixed(1)}</td>{/each}
              </tr>
              <tr>
                <th style="padding: 0 0.8cqw; font-weight: normal; text-align: left;">山の高さ (mV)</th>
                {#each rows as row (row.label)}<td style="padding: 0 0.8cqw;">{row.peak === null ? '—' : row.peak.toFixed(1)}</td>{/each}
              </tr>
            </tbody>
          </table>
          <div style="text-align: left; font-size: 1.15em;">{@render children?.()}</div>
        </div>
        <div>
          <div {@attach fitted(size => voltageChart(size, r, k, labels, STEADY_WINDOW), 360, 110)}></div>
          定常電流の入力（{SHOWN_CURRENT} μA/cm²）
          <div {@attach fitted(size => rateChart(size, r), 360, 140)}></div>
          I-f カーブ
        </div>
      </div>
    {:else if name === 'tests'}
      {@const shown = [
        { r: inputs[0], k: inputs[0].input.values.indexOf(KISTLER_SIGMA), window: TESTS_WINDOW, title: 'Kistler et al. 1997', formula: KISTLER_FORMULA },
        { r: inputs[1], k: 0, window: TESTS_WINDOW, title: 'cf. Kepler et al. 1992 fig 8', formula: QUASI_FORMULA },
      ]}
      <div style="display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 2cqw; font-size: 2.1cqw; text-align: center; align-items: start;">
        {#each shown as c (c.title)}
          <div>
            <div {@attach fitted(size => currentChart(size, c.r, c.k, c.window), 360, 60)}></div>
            <!-- 膜電位の図の右上に、線の凡例と列ごとの Γ を箱で重ねる -->
            <div style="position: relative;">
              <div {@attach fitted(size => voltageChart(size, c.r, c.k, labels, c.window, 0.55), 360, 200)}></div>
              <div style="position: absolute; top: 0.3cqw; right: 0.3cqw; padding: 0.2cqw 0.6cqw; border: 1px solid #bbb; background: white; font-size: 0.7em; text-align: left; line-height: 1.3;">
                {#each labels as label, i (label)}
                  {@const gamma = i > 0 ? c.r.crossings[label]?.[c.k]?.gamma : undefined}
                  <div style="display: flex; align-items: center; gap: 0.5cqw; white-space: nowrap;">
                    {@render swatch(i)}{labelOf(label)}{#if i > 0}（Γ = {gamma ? gamma.value.toFixed(2) : '—'}）{/if}
                  </div>
                {/each}
              </div>
            </div>
            <span style="font-size: 0.85em; white-space: nowrap;">{@html math(c.formula)}</span><br /><span style="font-size: 0.85em;">（{c.title}）</span>
          </div>
        {/each}
      </div>
    {:else}
      {@const first = inputs[0]}
      <!-- どちらの形にも同じ電流を入れるので、電流はほかのページの区画の図と同じ右上に 1 本だけ置く -->
      <div style="position: absolute; top: 1.5cqw; right: 5cqw; width: 30cqw; font-size: 1.8cqw; text-align: center;">
        <div {@attach fitted(size => currentChart(size, first, 0, KISTLER_WINDOW), 360, 60)}></div>
        <span style="white-space: nowrap;">soma に入れる電流（Kistler、平均 15）</span>
        <div style="font-size: 0.85em; white-space: nowrap;">張り付き：−40 mV 超が 5 ms 以上続いた割合</div>
      </div>
      <div style="display: grid; grid-template-columns: 1fr 1fr; column-gap: 3cqw; font-size: 2cqw; text-align: center; align-items: start;">
        {#each NET_SHAPES as shape, i (shape.input)}
          {@const r = inputs[i]}
          <div>
            <div {@attach fitted(size => voltageChart(size, r, 0, labels, KISTLER_WINDOW, 0, hidden), 360, 150)}></div>
            <div style="width: 16cqw; margin: 0.3cqw auto 0;"><Cell used={shape.used} replaced={shape.replaced} /></div>
            {shape.title}
            <!-- 行はモデルで、名前に線の見本を付けてこのページの凡例にする -->
            <table style="margin: 0.4cqw auto 0; border-collapse: collapse; font-size: 0.9em; line-height: 1.3;">
              <tbody>
                <tr>
                  <th></th>
                  {#each ['張り付き (%)', 'Γ', '発火の数'] as head (head)}<th style="padding: 0 0.8cqw; font-weight: normal; white-space: nowrap;">{head}</th>{/each}
                </tr>
                {#each netRows(r) as row, j (row.label)}
                  <tr>
                    <th style="padding: 0 0.8cqw; font-weight: normal; text-align: left;"><button type="button" title="膜電位の線を出し入れする" onclick={() => toggle(row.label)} style="display: inline-flex; align-items: center; gap: 0.5cqw; white-space: nowrap; padding: 0; border: none; background: none; font: inherit; color: inherit; cursor: pointer; opacity: {hidden.includes(row.label) ? 0.35 : 1};">{@render swatch(j)}{labelOf(row.label)}</button></th>
                    <td style="padding: 0 0.8cqw;">{row.stuck.toFixed(1)}</td>
                    <td style="padding: 0 0.8cqw;">{row.gamma === null ? '—' : row.gamma.toFixed(2)}</td>
                    <td style="padding: 0 0.8cqw;">{row.count}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {/each}
      </div>
      <div style="font-size: 2.3cqw; margin-top: 0.4cqw;">{@render children?.()}</div>
    {/if}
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
      <table style="font-size: 2.1cqw; border-collapse: collapse; margin: 0 auto;">
        <thead>
          <tr>
            <th style="padding-right: 1cqw; font-weight: normal;">{@html math('x')}</th>
            {#each table.columns as column (column)}<th style="padding: 0.4cqw 1cqw; font-weight: normal;">{@html math(column.replaceAll('z_{1}', 'z').replace(/^(\\?[A-Za-z]+)/, '$1_x'))}</th>{/each}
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
      <div style="font-size: 2cqw; margin: 0.8cqw 0 0;">{@html math(equationTex(table), true)}</div>
    {/each}
  {:else if name === 'space'}
    <Space3d space={simpleSpace(r.space)} labels={r.gates.map(g => g.toLowerCase())} box="h-[26cqw]" ends small="text-[1.1cqw]" large="text-[1.3cqw]" />
  {:else if name === 'field' && r.field}
    {@const field = r.field}
    {#each field.latents as entry (entry.latent)}
      <div style="display: grid; grid-template-columns: {stacked ? '250fr 45fr' : '250fr 250fr 45fr'}; gap: {stacked ? '0.5cqw 1.5cqw' : '1.5cqw'}; width: 100%; margin: 0 auto; font-size: 2.1cqw; text-align: center; align-items: start;">
        {#snippet learned()}<div>
            <div {@attach fitted(size => fieldPanel(size, field.V, entry, 'learned'), 250, 190)}></div>
            SINDy による {@html math('dz/dt')}
          </div>{/snippet}
        {#snippet projected()}<div>
            <div {@attach fitted(size => fieldPanel(size, field.V, entry, 'original'), 250, 190)}></div>
            Galerkin 射影
          </div>{/snippet}
        {#if stacked}
          <!-- 縦に積むときは Galerkin 射影を上、SINDy を下に置き、凡例は右に 2 段ぶち抜く -->
          {@render projected()}
          <div style="grid-row: span 2;" {@attach fitted(size => fieldLegend(size, entry), 45, 190)}></div>
          {@render learned()}
        {:else}
          {@render learned()}
          {@render projected()}
          <div {@attach fitted(size => fieldLegend(size, entry), 45, 190)}></div>
        {/if}
      </div>
    {/each}
  {/if}
{/if}
