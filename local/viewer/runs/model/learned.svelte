<!-- 学習した縮約（圧縮器 PCA・AE と右辺 SINDy・UDE を学習する）の学習器 1 本の中身。共通の層（../model.svelte）が学習器のカードの下に置く：
  学習データ（どの元のモデルをどの電流で回し、どの区画を学習に使ったか。その下に学習に使った列（内部電流・膜電位・群のゲート）の時系列。区画と時間の範囲はゲート空間の図と共有する。学習した入力のページへ移る口）、
  圧縮器「群のゲートを潜在 z で表せるか」（設定と、PCA なら数値入りの encoder と decoder・寄与率、AE なら隠れ層の幅。ゲート空間の軌道と圧縮の軸、AE は encoder の等高線）、
  右辺「z の動きを式で表せるか」（SINDy なら学習した式と項ライブラリ、UDE なら層。定常値と時定数、(V, z) 平面の流れ）。開いているタブは学習器を移っても保つ。
  学習データの上で z から戻したゲートと誤差、z の時間変化は、学習した入力（学習の系列）の入力のページの 1 組（../inputs/learned.svelte）が、ほかの入力と同じ図で見せる。
  ゲート空間の学習データの軌道は、描く区画と時間の範囲（幅と始まり）を圧縮のカードの操作欄で選び、最初は学習した最初の区画の先頭 1000 ms。 -->
<script lang="ts" module>
  /** 学習器の中で開いているタブ。学習器や実験を移っても保つ。 */
  const stage = $state<{ tab: 'compressor' | 'rhs' }>({ tab: 'compressor' });
  import type { Window } from '../../../../shared/api/common.ts';
  import type { GateField, Learner, RhsField } from '../../../../shared/api/model.ts';
  import { span } from '../../lib/app/selection.svelte.ts';
  import * as Plot from '@observablehq/plot';
  import { lineChart } from '../../lib/draw/charts.ts';
  import { math } from '../../lib/draw/tex.ts';
  import { axis, plot, PLOT_BASE, type Size } from '../../lib/draw/plot.ts';
  import { gateColor, PALETTE, SERIES } from '../../lib/draw/palette.ts';
  import Card from '../../lib/draw/Card.svelte';
  import Space3d from './space3d.svelte';
  import { summaryValue } from '../../lib/draw/text.ts';
  import { coefficientTables, equationTex, gateDomain, gridEdges, pcaTex, levelsOn, spaceOn, WIDTHS, windowOf, arcTicks, flatRows, symmetricLimit } from './learned.ts';

  /** 群のゲートの定常値の比べ。ゲートごとの色で、実線が元のゲートの x̄(V)、破線が学習器の z∞(V) を decoder で戻したもの。 */
  export function gateSteadyChart(size: Size, gates: GateField[], order: string[], vDomain: [number, number]): Element {
    return lineChart(size, {
      traces: gates.flatMap(g => {
        const color = gateColor(g.gate, order, SERIES);
        const name = g.gate.toLowerCase();
        return [
          { label: `${name}（元のゲート）`, points: g.steady[0].points, color },
          { label: `${name}（学習器）`, points: g.steady[1].points, color, dashed: true },
        ];
      }),
      xDomain: vDomain,
      yDomain: [0, 1],
      xLabel: '膜電位 V (mV)',
      yLabel: '定常値',
    });
  }

  /** 群のゲートの時定数の比べ（対数軸）。ゲートごとの色の実線が元のゲートの τ(V)、黒の破線が学習器の z が戻る時定数（潜在が 1 本なので、戻したどのゲートもこの速さ）。 */
  export function gateTauChart(size: Size, gates: GateField[], order: string[], vDomain: [number, number]): Element {
    return lineChart(size, {
      traces: [...gates.map(g => ({ label: `${g.gate.toLowerCase()}（元のゲート）`, points: g.tau[0].points, color: gateColor(g.gate, order, SERIES) })), { label: '学習器（まとめた 1 本）', points: gates[0]?.tau[1].points ?? [], color: PALETTE.ink, dashed: true }],
      xDomain: vDomain,
      xLabel: '膜電位 V (mV)',
      yLabel: 'τ (ms)',
      yScale: 'log',
    });
  }

  /** 係数の色（0 を白、正を青、負を赤）と、その上の数字の色。limit は色の幅。 */
  export function coefficientColor(limit: number): { fill: (xi: number) => string; ink: (xi: number) => string } {
    const scale = Plot.scale({ color: { type: 'diverging', scheme: 'RdBu', domain: [-limit, limit], pivot: 0 } });
    return {
      fill: xi => String(scale.apply(xi)),
      ink: xi => (Math.abs(xi) > 0.6 * limit ? 'white' : PALETTE.ink),
    };
  }

  /** 圧縮の軸を目盛りで等分する数。 */
  const TICKS = 8;

  /** 目盛りの z の見出し（有効 2 桁）。 */
  const tickLabel = (z: number) => String(Number(z.toPrecision(2)));

  /**
   * ゲートの空間を 2 本のゲートの平面に写した図（卒論の図 4.2 の形）。縦横は同じ範囲・同じ縮尺。青い細線は学習データの軌道、
   * 赤い太線は圧縮の軸（decoder の曲線）で、矢印は z が増える向き、点の数字はその位置の z。
   * levels があれば（AE）、目盛りと同じ z の encoder の等高線を細線で重ね、どの状態が軸のどの目盛りへ寄せられるかを見せる。
   */
  export function gateSpaceChart({ width }: Size, view: ReturnType<typeof spaceOn>, levels: ReturnType<typeof levelsOn>, xLabel: string, yLabel: string): Element {
    const xs = view.data.flatMap(d => d.points.map(p => p.x));
    const ys = view.data.flatMap(d => d.points.map(p => p.y));
    // どちらの軸もゲート（0〜1 の無次元）なので、縦横を同じ範囲・同じ縮尺にする
    const xDomain = gateDomain([...xs, ...ys]);
    const yDomain = xDomain;
    const tickOf = (points: { x: number; y: number; z: number }[]) => arcTicks(points, TICKS, xDomain[1] - xDomain[0], yDomain[1] - yDomain[0]);
    const axisPoints = view.axes.flatMap(a => a.points.map(p => ({ ...p, latent: a.latent })));
    const ticks = view.axes.flatMap(a => tickOf(a.points));
    const heads = view.axes.flatMap(a => {
      const end = a.points[a.points.length - 1];
      const from = a.points[Math.floor(a.points.length * 0.9)];
      return end && from ? [{ latent: a.latent, from, end }] : [];
    });
    const contours = [];
    if (levels) {
      const [x1, x2] = gridEdges(levels.xs);
      const [y1, y2] = gridEdges(levels.ys);
      for (const entry of levels.latents) {
        const thresholds = tickOf(view.axes.find(a => a.latent === entry.latent)?.points ?? []).map(t => t.z);
        contours.push(Plot.contour(entry.values, { x1, x2, y1, y2, width: levels.xs.length, height: levels.ys.length, thresholds, stroke: PALETTE.rust, strokeOpacity: 0.45, strokeWidth: 1, strokeDasharray: '4 3', fill: 'none', clip: true }));
      }
    }
    const side = Math.min(Math.max(280, width), 480);
    const left = 50;
    const top = 20;
    const square = side - left - PLOT_BASE.marginRight;
    return Plot.plot({
      ...PLOT_BASE,
      width: side,
      height: square + top + PLOT_BASE.marginBottom,
      marginLeft: left,
      marginTop: top,
      ariaLabel: `${xLabel}と${yLabel}のゲート空間`,
      x: { domain: xDomain, ...axis(xLabel) },
      y: { domain: yDomain, label: yLabel, labelArrow: 'none' },
      marks: [...contours, ...view.data.map(d => Plot.line(d.points, { x: 'x', y: 'y', stroke: PALETTE.blue, strokeWidth: 1, strokeOpacity: 0.7, clip: true })), Plot.line(axisPoints, { x: 'x', y: 'y', z: 'latent', stroke: PALETTE.rust, strokeWidth: 3, clip: true }), Plot.arrow(heads, { x1: h => h.from.x, y1: h => h.from.y, x2: h => h.end.x, y2: h => h.end.y, stroke: PALETTE.rust, strokeWidth: 3, headLength: 12, clip: true }), Plot.text(heads, { x: h => h.end.x, y: h => h.end.y, text: 'latent', fill: PALETTE.rust, stroke: PALETTE.paper, strokeWidth: 3, paintOrder: 'stroke', dx: -10, dy: -12, textAnchor: 'end', fontSize: 12, fontWeight: 600 }), Plot.dot(ticks, { x: 'x', y: 'y', r: 3, fill: PALETTE.rust, clip: true }), Plot.text(ticks, { x: 'x', y: 'y', text: t => tickLabel(t.z), fill: PALETTE.rust, stroke: PALETTE.paper, strokeWidth: 3, paintOrder: 'stroke', dx: 6, dy: 10, textAnchor: 'start', fontSize: 11, clip: true })],
    });
  }

  /**
   * (V, z) 平面の流れ。地の色は学習器の右辺 dz/dt（赤は z が下がる、青は上がる。色の範囲は絶対値の 95% 分位で切る）、
   * 黒い破線はその図の色が 0 になる線（左は学習器の z の nullcline dz/dt = 0、右は元のモデルの nullcline）。
   */
  export function fieldChart({ width, height }: Size, v: number[], entry: RhsField['latents'][number], source: 'learned' | 'original' = 'learned'): Element {
    const [x1, x2] = gridEdges(v);
    const [y1, y2] = gridEdges(entry.z);
    const learned = flatRows(entry.learned);
    const original = flatRows(entry.original);
    // 色の範囲は学習器の値で決め、元のモデルの図も同じ範囲で塗る（左右の色を見比べられるように）
    const limit = symmetricLimit(learned, 0.95);
    const grid = { x1, x2, y1, y2, width: v.length, height: entry.z.length };
    const shown = source === 'learned' ? learned : original;
    const label = source === 'learned' ? `学習器の d${entry.latent}/dt` : `元のゲートの式から作った d${entry.latent}/dt`;
    return Plot.plot({
      ...PLOT_BASE,
      width: Math.max(280, width),
      height,
      ariaLabel: `膜電位と ${entry.latent} の平面の${source === 'learned' ? '学習器の' : '元のモデルの'}右辺`,
      // 等高線は 0 の領域を閉じた多角形で描くので、格子の外枠に沿った辺も引く。表示を 1 マス内側に絞り、その辺を枠の外へ出す
      x: { domain: [v[1], v[v.length - 2]], ...axis('膜電位 V (mV)') },
      y: { domain: [entry.z[1], entry.z[entry.z.length - 2]], label: entry.latent, labelArrow: 'none' },
      color: { type: 'linear', scheme: 'rdbu', domain: [-limit, limit], clamp: true, legend: true, label },
      marks: [
        Plot.raster(shown, { ...grid, fill: Plot.identity, imageRendering: 'pixelated', clip: true }),
        // それぞれの図に、自分の色が 0 になる線だけを引く
        Plot.contour(shown, { ...grid, thresholds: [0], stroke: PALETTE.ink, strokeWidth: 2, strokeDasharray: '6 4', fill: 'none', clip: true }),
      ],
    });
  }

  /** 時間の範囲の幅の見出し。 */
  const widthLabel = (width: number) => (width > 0 ? `${width} ms` : '全体');
</script>

<script lang="ts">
  let {
    r,
    onInput,
    comps = $bindable(),
    range = $bindable(),
  }: {
    r: Learner;
    /** 学習した入力のページを開く。 */
    onInput?: (input: string) => void;
    /** ゲート空間と学習データの図に描く区画と時間の範囲。頼み方に入るので、共通の層（../model.svelte）へ返す。 */
    comps: string[] | undefined;
    range: Window | undefined;
  } = $props();

  // 時間の範囲（幅と始まり）はモデルのページと共有する。学習データの長さは答えが来てから分かる
  $effect(() => {
    range = span.width > 0 ? windowOf(span.start, span.width, r.trail?.duration ?? Infinity) : undefined;
  });

  /** 学習器の中のタブ：圧縮器と右辺。 */
  const STAGES = ['compressor', 'rhs'] as const;
  /** 圧縮器と右辺の表示名。 */
  const KIND: Record<string, string> = { pca: 'PCA', ae: 'AE', sindy: 'SINDy', ude: 'UDE' };

  const compressor = $derived(r.compressor);
  const rhs = $derived(r.rhs);
  const gates = $derived(r.gates);
  const setup = (label: string) => r.setup.find(s => s.label === label)?.value ?? '';

  /** ゲートの空間の図の横軸と縦軸にするゲートの位置（群のゲートの順）。ゲートが 3 本以上なら選ぶ。 */
  let axisX = $state(0);
  let axisY = $state(1);
</script>

{#snippet row(label: string, value: string)}
  <tr><th scope="row" class="pr-4 !text-left font-normal whitespace-nowrap">{label}</th><td class="font-mono">{value}</td></tr>
{/snippet}

{#snippet trailControls(t: NonNullable<Learner['trail']>)}
      {#if t.comps.length > 1}
        <fieldset class="control">
          <legend>描く区画</legend>
          <div>
            {#each t.comps as c (c)}
              <label><input type="checkbox" value={c} checked={t.shown.includes(c)} onchange={e => (comps = e.currentTarget.checked ? [...t.shown, c] : t.shown.filter(n => n !== c))} />{c}</label>
            {/each}
          </div>
        </fieldset>
      {/if}
      <label class="control"
          >範囲の幅 <select bind:value={span.width}>
            {#each WIDTHS as w (w)}<option value={w}>{widthLabel(w)}</option>{/each}
          </select></label
        >
      {#if span.width > 0 && span.width < t.duration}
        <label class="control"
          >始まり <output>{Math.round(t.window[0])} ms</output>
          <input type="range" min="0" max={t.duration - span.width} step={span.width / 4} bind:value={span.start} /></label
        >
      {/if}
{/snippet}

{#snippet percent(value: number)}{(value * 100).toFixed(value < 0.001 ? 3 : 1)} %{/snippet}

{#if r}
  <p class="!my-0 font-mono text-sm">群のゲート → <span class="text-green">圧縮器 {KIND[compressor.kind]}</span> → 潜在 z → <span class="text-green">右辺 {KIND[rhs.kind]}</span> → dz/dt</p>
  <Card kicker="学習データ" title={r.train ?? '無い'} subtitle={r.training?.run ?? ''}>
    {#snippet controls()}
      {#if r.trail}{@render trailControls(r.trail)}{/if}
    {/snippet}
    {#if r.training}
      {@const d = r.training}
      <table>
        <tbody>
          {@render row('回したネット', `${d.target}（置き換えずに元の式のまま）`)}
          {@render row('電流', [d.current, ...d.params].join('・'))}
          {@render row('刺激する区画', d.stim)}
          {@render row('長さと刻み', `${d.duration} ms・dt ${d.dt} ms`)}
          {@render row('学習に使った区画', `${d.comps.join('・')}（${d.chosen ? '1 区画に絞った' : '型が同じ全区画'}）`)}
          {@render row('圧縮器が学ぶ対', `${r.io.compressor.from.join(', ')} → ${r.io.compressor.to.join(', ')}`)}
          {@render row('右辺が学ぶ対', `${[...r.io.rhs.state, ...r.io.rhs.given].join(', ')} → ${r.io.rhs.target.join(', ')}`)}
        </tbody>
      </table>
      {#if r.dataset && r.trail}
        {@const ds = r.dataset}
        {@const w = r.trail.window}
        <h4>学習に使った列 <small class="font-normal text-muted-foreground">{r.trail.shown.join('、') || '区画なし'}、{Math.round(w[0])}–{Math.round(w[1])} ms</small></h4>
        {#if ds.current.length > 0}
          <figure>
            <figcaption>内部電流 I_internal <small>隣の区画との結合電流。注入した区画では注入電流も含む</small></figcaption>
            <div {@attach plot(size => lineChart(size, { traces: ds.current, xDomain: w, xLabel: '時間 (ms)', yLabel: 'I_internal (µA/cm²)' }))}></div>
          </figure>
        {/if}
        <figure>
          <figcaption>膜電位 V <small>右辺が受ける {r.io.rhs.given.join(', ')}</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: ds.voltage, xDomain: w, xLabel: '時間 (ms)', yLabel: 'V (mV)' }))}></div>
        </figure>
        <figure>
          <figcaption>群のゲート <small>圧縮器が受ける {r.io.compressor.from.join(', ')}</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: ds.gates, xDomain: w, xLabel: '時間 (ms)', yLabel: 'ゲート' }))}></div>
        </figure>
      {/if}
      {#if r.train && onInput}
        {@const train = r.train}
        <button type="button" class="not-prose rounded-md border border-line px-3 py-1 text-sm hover:bg-line/40" onclick={() => onInput(train)}>学習した入力 <span class="font-mono">{train}</span> のページを開く</button>
      {/if}
    {/if}
    {#snippet info()}
      <p>学習器は、群のゲートを潜在 z へまとめる圧縮器と、z の動きを決める右辺の組。下の「圧縮器」の段が前者、「右辺」の段が後者の中身。学習は圧縮器を先に当て、その z の軌道に右辺を合わせる。</p>
      <p>学習データは、置き換える前の元のモデルを学習用の電流で回した波形。学習に使った区画ごとに、群のゲートの軌道と膜電位を時刻ごとの行として並べる。</p>
      <p>圧縮器は群のゲートの軌道だけを受けて潜在 z を作る。右辺は、その z と膜電位 V（膜電位も同定する形では隣の区画からの電流）を受け、z の時間微分を当てる。学習データの上の z、z から戻したゲート、置き換えたモデルの発火は、学習した入力のページにある。</p>
    {/snippet}
  </Card>

  {@const t = r.trail}
  {@const space = r.space}
  {@const iy = gates.length > 1 ? axisY : 0}
  {@const scope = t ? `${t.shown.join('、') || '区画なし'}、${Math.round(t.window[0])}–${Math.round(t.window[1])} ms` : '学習データの軌道は無い'}
  <div class="not-prose flex flex-wrap items-end gap-1 border-b border-line" role="tablist">
    {#each STAGES as st (st)}
      <button type="button" role="tab" aria-selected={stage.tab === st} class={['-mb-px rounded-t-md border px-4 py-2 text-left', stage.tab === st ? 'border-line border-b-paper bg-paper' : 'border-transparent text-muted-foreground hover:text-ink']} onclick={() => (stage.tab = st)}
        ><span class="block text-xs font-semibold text-green">{st === 'compressor' ? '圧縮器' : '右辺'}</span><span class="block font-mono text-sm">{KIND[st === 'compressor' ? compressor.kind : rhs.kind]}</span></button
      >
    {/each}
  </div>
  {#if stage.tab === 'compressor'}
  <p class="note !my-0">群のゲートを潜在 z で表せるか。{#if r.train}学習した入力 <span class="font-mono">{r.train}</span> の上。{/if}受ける列 <span class="font-mono">{r.io.compressor.from.join(', ')}</span> → 返す列 <span class="font-mono">{r.io.compressor.to.join(', ')}</span>。</p>
  <Card kicker="圧縮器" title={KIND[compressor.kind]} subtitle="群のゲートと潜在 z の行き来（encoder と decoder）">
    {#if compressor.kind === 'pca'}
      <div class="overflow-x-auto">{@html math(pcaTex(gates, compressor.components, compressor.mean), true)}</div>
    {/if}
    <table>
      <tbody>
        {@render row('設定', setup('圧縮器'))}
        {#if compressor.kind === 'pca'}
          <tr
            ><th scope="row" class="pr-4 !text-left font-normal whitespace-nowrap">寄与率</th><td class="font-mono"
              >保持した {compressor.kept} 本で {@render percent(compressor.explained)}（成分ごと {#each compressor.ratios as ratio, i (i)}{#if i > 0}・{/if}{@render percent(ratio)}{/each}）</td
            ></tr
          >
        {:else if compressor.kind === 'ae'}
          {@render row('隠れ層の幅', String(compressor.hidden))}
        {/if}
      </tbody>
    </table>
    {#snippet info()}
      {#if compressor.kind === 'pca'}<p>上の式は、学習した主成分の向きと平均を入れた encoder（ゲート → z）と decoder（z → ゲート）。寄与率は各主成分が群のゲートの分散の何割を持つか。</p>{/if}
      {#if compressor.kind === 'ae'}<p>AE は tanh の 2 層のネットワークで、重みは載せない。何をしているかは下の、ゲート空間の赤い軸で見る。</p>{/if}
    {/snippet}
  </Card>

  <Card kicker="圧縮器" title="ゲート空間のどの向きへ潰すか" subtitle={scope}>
    {#snippet controls()}
      {#if t}{@render trailControls(t)}{/if}
      {#if gates.length > 3}
        <label class="control"
          >横軸 <select bind:value={axisX}>
            {#each gates as g, i (g)}<option value={i}>{g.toLowerCase()}</option>{/each}
          </select></label
        >
        <label class="control"
          >縦軸 <select bind:value={axisY}>
            {#each gates as g, i (g)}<option value={i}>{g.toLowerCase()}</option>{/each}
          </select></label
        >
      {/if}
    {/snippet}
    <div class="not-prose">
      <figure>
        {#if gates.length === 3}
          <figcaption>ゲート空間（3 本） <small>{t ? '青：学習データの軌道、' : ''}赤：圧縮の軸と z の目盛り。ドラッグで回し、ホイールで拡大</small></figcaption>
          <Space3d {space} labels={gates.map(g => g.toLowerCase())} />
        {:else if gates.length > 1}
          <figcaption>ゲート空間 <small>{t ? '青：学習データの軌道、' : ''}赤：圧縮の軸（矢印は z が増える向き）{space.levels.length > 0 ? '、赤の破線：同じ目盛りへ寄せられる状態' : ''}</small></figcaption>
          <div {@attach plot(size => gateSpaceChart(size, spaceOn(space, axisX, iy), levelsOn(space, axisX, iy), gates[axisX].toLowerCase(), gates[iy].toLowerCase()))}></div>
        {:else}
          <p class="note">群のゲートが 1 本なので、ゲート空間の図は無い。</p>
        {/if}
      </figure>
    </div>
    {#snippet info()}
      <p>左はゲート {gates.map(g => g.toLowerCase()).join('・')} を座標にした空間で、赤い軸が decoder の曲線（z の値ひとつに戻すゲートの組）。発火のたびに状態が青い軌道を回り、圧縮器はその状態を赤い軸の上の目盛り z に置き換え、軸から離れた分を捨てる。{gates.length === 3 ? 'ゲートが 3 本なので、3 本とも座標にした立体で描く（AE の encoder の等高線は面になるので描かない）。' : gates.length > 3 ? 'ゲートが 4 本以上あるので、横軸と縦軸の 2 本を選んで写している。' : ''}どの軸も同じ縮尺。</p>
      {#if compressor.kind === 'pca'}<p>PCA の軸はまっすぐで、軌道が最も広がる向き（主成分）を向く。同じ z へ寄せられる状態は、軸に垂直な直線の上に並ぶ。</p>{/if}
      {#if compressor.kind === 'ae'}<p>AE の軸は曲がれる。赤の破線は encoder の等高線で、破線の上の状態はどれも、破線が軸と交わる目盛りの z へ寄せられる。破線が軸に垂直でない所では、軌道から軸へまっすぐ下ろした点とは違う目盛りに読まれる。</p>{/if}
      <p>軸から離れた分をどれだけ捨てるか（z から戻したゲートと元のゲートの隙間）と z の時間変化は、学習した入力のページで、この学習器を使うモデルを列に選んで見る。z の目盛りや向きは圧縮器ごとに任意なので、手法の間で z の値どうしを比べない。</p>
    {/snippet}
  </Card>

  {#if r.dataset && r.trail && r.dataset.rebuilt.length > 0}
    {@const ds = r.dataset}
    {@const w = r.trail.window}
    <Card kicker="圧縮器" title="学習データを圧縮する前と後" subtitle={scope}>
      {#snippet controls()}
        {@render trailControls(r.trail!)}
      {/snippet}
      <figure>
        <figcaption>群のゲート <small>実線は学習データ（圧縮の前）、破線は z から decoder で戻したもの（圧縮の後）</small></figcaption>
        <div {@attach plot(size => lineChart(size, { traces: [...ds.gates.map(t => ({ ...t, color: gateColor(t.label[0].toUpperCase(), r.gateOrder, SERIES) })), ...ds.rebuilt.map(t => ({ ...t, color: gateColor(t.label[0].toUpperCase(), r.gateOrder, SERIES), dashed: true }))], xDomain: w, xLabel: '時間 (ms)', yLabel: 'ゲート' }))}></div>
      </figure>
      <figure>
        <figcaption>潜在 z <small>群のゲートを encoder で写したもの</small></figcaption>
        <div {@attach plot(size => lineChart(size, { traces: ds.latent, xDomain: w, xLabel: '時間 (ms)', yLabel: 'z' }))}></div>
      </figure>
      {#snippet info()}
        <p>学習データの群のゲートを、上の式の encoder で z へ写し（下の図）、その z を decoder でゲートへ戻した（上の図の破線）。実線と破線の隙間が、圧縮で捨てた分。</p>
      {/snippet}
    </Card>
  {/if}

  {:else}
  <p class="note !my-0">z の動きを式で表せるか。状態 <span class="font-mono">{r.io.rhs.state.join(', ')}</span>、与える <span class="font-mono">{r.io.rhs.given.join(', ')}</span> → 当てる <span class="font-mono">{r.io.rhs.target.join(', ')}</span>。</p>
  {#if rhs.kind === 'sindy'}
    <Card kicker="右辺" title="学習した係数" subtitle={`0 でない係数 ${rhs.nnz} / ${rhs.size}`} moreLabel="式で見る">
      {@const grid = coefficientTables(rhs.equations, r.gates.map(g => g.toLowerCase()))}
      {@const paint = coefficientColor(Math.max(grid.limit, 1e-12))}
      <div class="not-prose flex flex-wrap gap-8 overflow-x-auto">
        {#snippet cell(xi: number)}
          <td class="border border-paper px-3 py-2 text-center font-mono text-xs" style="background: {paint.fill(xi)}; color: {paint.ink(xi)}" title={String(xi)}>{xi === 0 ? '' : summaryValue(xi)}</td>
        {/snippet}
        {#each grid.tables as table (table.target)}
          <div>
            <p class="mb-1 text-sm">{@html math(table.target)} の右辺</p>
            <table class="text-sm">
              <thead>
                <tr>
                  <th class="pr-2 text-right align-bottom text-xs font-normal">ゲート</th>
                  {#each table.columns as column (column)}<th class="px-2 pb-1 text-center align-bottom font-normal">{@html math(column)}</th>{/each}
                </tr>
              </thead>
              <tbody>
                {#each table.gates as gate, g (gate)}
                  <tr>
                    <th class="pr-3 text-right font-normal">{@html math(gate)}</th>
                    {#each table.values[g] as xi, i (i)}{@render cell(xi)}{/each}
                  </tr>
                {/each}
              </tbody>
            </table>
            {#if table.rest.length > 0}
              <table class="mt-2 text-sm">
                <tbody>
                  <tr>
                    <th class="pr-3 text-right text-xs font-normal">レートなし</th>
                    {#each table.rest as term (term.term)}<th class="px-2 text-center font-normal">{@html math(term.term)}</th>{/each}
                  </tr>
                  <tr>
                    <th></th>
                    {#each table.rest as term (term.term)}{@render cell(term.xi)}{/each}
                  </tr>
                </tbody>
              </table>
            {/if}
          </div>
        {/each}
      </div>
      <div {@attach node => void node.replaceChildren(Plot.legend({ color: { type: 'diverging', scheme: 'RdBu', domain: [-grid.limit, grid.limit], pivot: 0, label: '係数' } }))}></div>
      <table>
        <tbody>
          {@render row('設定', setup('右辺'))}
          {@render row('潜在', r.latents.map((l, i) => `z${i + 1} = ${l}`).join('、'))}
          {@render row('項ライブラリ', rhs.library.join('・') || '—')}
          {#if rhs.settings.length > 0}{@render row('ほかの設定', rhs.settings.join('・'))}{/if}
        </tbody>
      </table>
      {#snippet more()}
        {#each rhs.equations as equation (equation.target)}
          <div class="overflow-x-auto">{@html math(equationTex(equation), true)}</div>
        {/each}
      {/snippet}
      {#snippet info()}
        <p>ヒートマップは係数 Ξ を、当てる対象の時間微分ごとに、縦にレートの因子のゲート、横にレートの種類（α(V)・β(V)）と掛ける単項（1・z）で並べたもの。レートを含まない項（V・1・z）は下の 1 行。色は係数の符号と大きさで、白（数字なし）は疎回帰で 0 に落とした項。「式で見る」は Ξ Θ(z, V) を学習した係数で書き下したもの。項をレートの因子（α(V)・β(V)）ごとにまとめ、因子 1 つにつき 1 行で書く。レートを含まない項（V・1・z）は最後の行。0 の係数（疎回帰で落とした項）は書かない。</p>
      {/snippet}
    </Card>
    {#if r.dataset && r.trail && r.dataset.latent.length > 0}
      {@const ds = r.dataset}
      {@const w = r.trail.window}
      <Card kicker="右辺" title="SINDy に与えた教師データ" subtitle={`${r.trail.shown.join('、') || '区画なし'}、${Math.round(w[0])}–${Math.round(w[1])} ms`}>
        {#snippet controls()}
          {@render trailControls(r.trail!)}
        {/snippet}
        <figure>
          <figcaption>状態 {r.io.rhs.state.join(', ')} <small>圧縮器が学習データのゲートから作った潜在</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: ds.latent, xDomain: w, xLabel: '時間 (ms)', yLabel: 'z' }))}></div>
        </figure>
        <figure>
          <figcaption>与える {r.io.rhs.given.join(', ')} <small>学習データの膜電位</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: ds.voltage, xDomain: w, xLabel: '時間 (ms)', yLabel: 'V (mV)' }))}></div>
        </figure>
        <figure>
          <figcaption>当てる {r.io.rhs.target.join(', ')} <small>z を差分で微分したもの（pysindy の既定）</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: ds.slope, xDomain: w, xLabel: '時間 (ms)', yLabel: 'dz/dt (1/ms)' }))}></div>
        </figure>
        {#snippet info()}
          <p>SINDy の疎回帰が受けた列そのもの。状態 z と与える V から項ライブラリの各項を時刻ごとに計算し、その一次結合で dz/dt を当てる係数を、上のヒートマップの値として選んだ。dz/dt は z の時系列から pysindy の既定の差分（中は中心差分、両端は 2 次の片側差分）で作り、学習に使った区画の軌道をまたがない。</p>
        {/snippet}
      </Card>
    {/if}
  {:else if rhs.kind === 'ude'}
    <Card kicker="右辺" title="ネットワーク">
      <table>
        <tbody>
          {@render row('層', rhs.layers.map(l => l.join('×')).join('・'))}
          {#each Object.entries(rhs.losses) as [key, value] (key)}{@render row(key, summaryValue(value))}{/each}
        </tbody>
      </table>
    </Card>
  {/if}
  {#if r.field?.gates}
    {@const fg = r.field.gates}
    {@const vDomain = [r.field.V[0], r.field.V[r.field.V.length - 1]] as [number, number]}
    <Card kicker="右辺" title="群のゲートが落ち着く先と戻る速さを保つか" subtitle="膜電位を V に固定したときの定常値と時定数。仕方によらず元のゲートの言葉で読む">
      <div class="not-prose grid gap-4 md:grid-cols-2">
        <figure>
          <figcaption>定常値 <small>実線：元のゲート x̄(V)、破線：学習器の z∞(V) をゲートに戻したもの</small></figcaption>
          <div {@attach plot(size => gateSteadyChart(size, fg, r.gateOrder, vDomain))}></div>
        </figure>
        <figure>
          <figcaption>時定数 <small>対数軸。実線：元のゲート τ(V)、黒の破線：学習器の z が戻る時定数</small></figcaption>
          <div {@attach plot(size => gateTauChart(size, fg, r.gateOrder, vDomain))}></div>
        </figure>
      </div>
      {#snippet info()}
        <p>元のゲートの式 ẋ = (x̄(V) − x)/τ(V) と同じ言葉で、学習器が群のゲートの動きをどこまで保つかを見る。膜電位を V に固定すると、元のゲートはそれぞれ定常値 x̄(V) へ時定数 τ(V) で戻る。学習器の z は z∞(V)（右辺 dz/dt = f(z, V) が 0 になる所）へ時定数 −1/(∂f/∂z) で戻り、z∞ を decoder でゲートに戻したものが破線の定常値になる。</p>
        <p>潜在は 1 本なので、戻したゲートはどれも同じ 1 つの速さで動く。群のゲートの実線の時定数が離れているほど、1 本の速さでは全部を保てない。定常値の破線が実線と重なる V の範囲では、学習器は落ち着く先を保っている。線が途切れる V では、落ち着く先が右辺の格子の中に無い。</p>
        <p>z の値そのものは仕方ごとに目盛りが違うので比べず、ゲートに戻してから比べる。時定数は z の目盛りに依らない。</p>
      {/snippet}
    </Card>
  {/if}

  {#if r.field}
    {@const field = r.field}
    <Card kicker="右辺" title="(V, z) 平面の流れ" subtitle="左は学習器の dz/dt、右は元のゲートの式から作った dz/dt。黒い破線はそれぞれの 0 の線（nullcline）">
      {#each field.latents as entry (entry.latent)}
        <figure>
          <figcaption>膜電位と {entry.latent} <small>左は学習器の d{entry.latent}/dt、右は元のゲートの式から作った d{entry.latent}/dt（色の範囲は同じ）。黒い破線はそれぞれの色が 0 になる線</small></figcaption>
          <div class="grid gap-4 md:grid-cols-2">
            <div style:--plot-height="320" {@attach plot(size => fieldChart(size, field.V, entry, 'learned'))}></div>
            <div style:--plot-height="320" {@attach plot(size => fieldChart(size, field.V, entry, 'original'))}></div>
          </div>
        </figure>
      {/each}
      {#snippet info()}
        <p>横に膜電位、縦に潜在を取った平面で、学習した右辺の向きを色で塗る。青い所では z が上がり、赤い所では下がる。黒い破線（dz/dt = 0）の上下で向きが変わるので、z はいつもこの線へ引かれる。この線が上の定常値の曲線そのもの。</p>
        <p>右の図は、元のモデルが z をどう動かすはずかを同じ平面に塗ったもの。元のモデルには z が無いので、各点の z を decoder でゲートに戻し、元のゲートの式で出したゲートの速度ベクトルを PCA の軸に射影して、z の速さとみなす。右の黒い破線はこの色が 0 になる線。左右の線が同じ形なら、学習器は元のモデルと同じ所へ z を引いている。</p>
        <p>右の線は元のゲートの式の nullcline（上と同じく decoder の曲線の上で求めたもの）。左右の線がずれる所では、学習器は z を元と違う所へ引く。軌道から遠い所は学習していないので、そこでの食い違いは置換系が軌道の外へ出たときにだけ効く。学習データと入力の軌道を重ねた (V, z) 平面は、入力のページにある。</p>
      {/snippet}
    </Card>
  {/if}
  {/if}
{/if}
