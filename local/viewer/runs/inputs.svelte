<!-- 入力 1 本の部品。実験のページが inputs のタブの入力の切り替えの下に置く。実験の系列 1 つ（runs/inputs/<入力>/ の、元のモデルと置き換えた列の run）で、問い「この入力で、置換系は元の発火を保つか」を、全体のざっくりした値から 1 本ずつの詳しい図の順に、上から：
  元の発火を保つか（回し終えたモデル × 掃引の値の Γ のヒートマップ。全部の点で Γ が値以上か、群分けの KAM の式(10)が値以下か、減らした状態の数でモデルを間引く。下で重ねるモデルと詳しく見るモデルを選ぶ操作もここにまとめ、当てた間引きで残ったモデルからだけ選ぶ）、
  入力と応答（掃引の点と区画を操作欄で選び、元の発火を保つかで選んだモデルを重ねて、注入電流、同じ時間軸の膜電位、発火の帯、その点の発火の数と Γ の各項）、
  元のモデルの波形（データそのもの。掃引の点と区画を操作欄で選び、注入電流と、区画ごとの膜電位・内部電流・ゲート・ゲートでない状態。最初は注入する区画と置き換える区画。学習の系列なら学習データの実態）、
  1 組（元の発火を保つかで選んだ詳しく見るモデル 1 本の、同じ時間の範囲で、潜在ごとに z と (V, z) 平面、その直下に元の状態を右辺に入れた傾き、下に圧縮で元のゲートに戻せるか）。傾きと圧縮は「何が小さいか」を見るもので、ずれの原因の判定ではない。
  学習の系列（モデルが学習した入力。元のモデルの run が学習データ）もほかの入力と同じ図で見せ、見出しの表に学習データにしたモデルを出す。
  線は計算する機械の inputs の口が全点を一度に返し、縦軸は全点で揃える。1 組と全区画の図は選んだ点だけを別に頼む。その入力で回した run の一覧は畳んで下に置く。 -->
<script lang="ts">
  import type { Experiments, ExperimentView, InputsReply, Line, SpikeTrain } from '../../../shared/api.ts';
  import { gammaCurves, keepsGamma, type GammaPoint } from './inputs.ts';
  import { rebuiltChart, ZOOMS } from './parts.svelte';
  import * as Plot from '@observablehq/plot';
  import { axis, plot, PLOT_BASE, type Size } from '../lib/draw/plot.ts';
  import { PALETTE } from '../lib/draw/palette.ts';
  import { later, Selection, SETTLE } from '../lib/app/selection.svelte.ts';
  import { ask } from '../lib/app/api.ts';
  import { lineChart, pathChart, responseChart, seriesLegend, spikeRowChart, stimulusChart, valueExtent, type SpikeMark, type Trace } from '../lib/draw/charts.ts';
  import Card from '../lib/draw/Card.svelte';
  import { summaryValue } from '../lib/draw/text.ts';

  let {
    view,
    input,
    version,
    measures,
    focused = $bindable(''),
  }: {
    view: ExperimentView;
    input: string;
    version: number;
    measures: Experiments['measures'];
    /** 詳しく見るモデル（元の発火を保つかで選んだもの）の名前を外へ渡す。実験のページが model のタブで使う。 */
    focused?: string;
  } = $props();

  /** この入力を回す組（宣言の順）。 */
  const pairs = $derived(view.pairs.filter(p => p.input === input));
  /** 回し終えた列のモデル。 */
  const done = $derived(pairs.filter(p => p.state === 'done').map(p => p.model));

  const selection = new Selection();
  $effect.pre(() => selection.choose(input));

  /** 実験の id。実験を読み直すたびに（同じ実験なら）変わらない。 */
  let viewId = $derived(view.id);
  let reply = $state.raw<InputsReply | string>();
  $effect(() => {
    const request = { experiment: viewId, input, comp: selection.comp, models: [...overlay] };
    void version;
    return later(
      () => ask('inputs', request),
      value => {
        if (typeof value !== 'string') selection.adopt(value.input, value.comp);
        reply = value;
      },
    );
  });

  /** 発火の表。重ねる列に依らず、回し終えた全部の列の指標だけを頼む。 */
  let scores = $state.raw<InputsReply | string>();
  $effect(() => {
    const request = { experiment: viewId, input, comp: selection.comp, models: [...done], waves: false };
    void version;
    return later(
      () => ask('inputs', request),
      value => (scores = value),
    );
  });

  /** 列の選び方。選んでいるのはモデルの集まり（undefined は既定で、一番小さい減らした数の最初の群分けを全部の仕方で）。
   * 群分けのチェックはその群分けのモデル（全部の仕方）、仕方のチェックはその仕方のモデル（全部の群分け）、減らした数のチェックはその行のモデルを、まとめて出し入れする。
   * どれも全部選んでいればチェック、一部なら途中の印。同じ群分けでも膜電位へ吸収すると減らした数が変わるので、群分けは数と群分けの対 <数>|<群分け> で持つ。 */
  type Pickable = { model: string; reduced: number; group: string; method: string };
  const pairKey = (p: { reduced: number; group: string }) => `${p.reduced}|${p.group}`;

  /** 選べるもの（減らした数ごとの群分けの並び、仕方）と、選んでいるモデル。 */
  function choose(items: Pickable[], picked: string[] | undefined) {
    const counts = [...new Set(items.map(p => p.reduced))].sort((x, y) => x - y);
    const rows = counts.map(n => ({ n, keys: [...new Set(items.filter(p => p.reduced === n).map(pairKey))] }));
    const methods = [...new Set(items.map(p => p.method))];
    const first = rows[0]?.keys[0];
    const models = picked ?? items.filter(p => pairKey(p) === first).map(p => p.model);
    /** 条件に合うモデルのうち、選んでいる数と全部の数。 */
    const state = (match: (p: Pickable) => boolean) => {
      const all = items.filter(match).map(p => p.model);
      const on = all.filter(m => models.includes(m)).length;
      return { all, checked: all.length > 0 && on === all.length, indeterminate: on > 0 && on < all.length };
    };
    return { rows, methods, models, state };
  }
  type Choice = ReturnType<typeof choose>;

  /** 膜電位に重ねる列（モデルの名前の集まり）。undefined は既定。 */
  let overlayPicked = $state<string[] | undefined>();
  /** 回し終えた列の、群分け・仕方・減らした状態の数（発火の表の答えから）。 */
  const doneColumns = $derived(typeof scores === 'object' ? scores.columns.map(c => ({ model: c.model, group: c.grouping, method: c.method, reduced: c.reduced })) : []);
  /** Γ のヒートマップの間引きの条件。gamma は掃引の全部の点で Γ ≥ 値（−1 は間引かない）、criterion は群分けの式(10)の左辺 ≤ 値
   * （Kepler 1992。小さいほどまとめてよい。undefined とスライダーの右端は間引かない）、reduced は出す減らした状態の数（undefined は全部）。 */
  type Thin = { gamma: number; criterion: number | undefined; reduced: number[] | undefined };
  /** 操作欄で動かしている条件（まだ当てていない）と、当てた条件。既定は Γ ≥ 0（偶然より悪いモデルを外す）を当てた状態。 */
  let thinning = $state<Thin>({ gamma: 0, criterion: undefined, reduced: undefined });
  let applied = $state<Thin>({ gamma: 0, criterion: undefined, reduced: undefined });
  /** 条件 t で残る列。 */
  function keptBy(reply: InputsReply, t: Thin): string[] {
    const top = criterionTop(reply);
    const bar = t.criterion ?? top;
    return reply.columns.filter(c => (t.reduced === undefined || t.reduced.includes(c.reduced)) && (t.gamma <= -1 || keepsGamma(reply, c.model, t.gamma)) && (bar >= top || (c.criterion !== null && c.criterion <= bar))).map(c => c.model);
  }
  /** 式(10)のスライダーの右端：列の式(10)の左辺の最大を 0.05 刻みで切り上げたもの。 */
  const criterionTop = (reply: InputsReply) => Math.ceil(Math.max(0.05, ...reply.columns.map(c => c.criterion ?? 0)) * 20) / 20;
  /** 当てた間引きで残った列。下で重ねる列と詳しく見る列は、ここからだけ選ぶ。 */
  const pickable = $derived.by(() => {
    if (typeof scores !== 'object') return [];
    const kept = keptBy(scores, applied);
    return doneColumns.filter(c => kept.includes(c.model));
  });

  /** 膜電位に重ねる列（宣言の順）。当てた間引きで残った列からだけ選ぶ。 */
  const overlay = $derived.by(() => {
    const models = choose(pickable, overlayPicked).models;
    return pickable.map(c => c.model).filter(m => models.includes(m));
  });

  /** 並びに値をまとめて入れるか外す。 */
  const toggleAll = <T,>(list: T[], values: T[], on: boolean): T[] => [...list.filter(v => !values.includes(v)), ...(on ? values : [])];

  /** 1 組に選んだ列（モデルの名前）。入力と応答で重ねている列からだけ選ぶ。重ねる列に無ければ、学習器を持つ最初の列（無ければ最初の列）。 */
  let chosen = $state('');
  const pairModel = $derived.by(() => (overlay.includes(chosen) ? chosen : (overlay.find(m => (view.models.find(x => x.name === m)?.parts.length ?? 0) > 0) ?? overlay[0] ?? '')));
  // 詳しく見るモデルを外へ渡す
  $effect(() => {
    focused = pairModel;
  });
  /** 再構成の図の範囲。選ぶ前（undefined）は計算する機械の既定（最初の発火の少し前から 50 ms）。点か列を替えたら既定に戻す。 */
  let zoom = $state<[number, number] | undefined>();
  $effect.pre(() => {
    void selection.point;
    void pairModel;
    zoom = undefined;
  });
  /** 元のモデルの波形に出す区画。選ぶ前（undefined）は、注入する区画と置き換える区画。 */
  let compsPicked = $state<string[] | undefined>();
  const comps = $derived.by(() => {
    if (compsPicked) return compsPicked;
    if (typeof reply !== 'object') return [];
    const { spec, replaceTargets, comps: all } = reply.input;
    return all.filter(c => c === (spec.stim ?? 'soma') || replaceTargets.includes(c));
  });
  /** 選んだ点の 1 組と全区画の図。点を動かしている間は頼まず、止まってから頼む。 */
  let detail = $state.raw<InputsReply | string>();
  $effect(() => {
    if (typeof reply !== 'object' || selection.point < 0) return;
    const request = {
      experiment: viewId,
      input,
      comp: selection.comp,
      models: pairModel ? [pairModel] : [],
      waves: false,
      pair: pairModel ? { model: pairModel, point: selection.point, zoom } : undefined,
      whole: comps.length > 0 ? { point: selection.point, comps: [...comps] } : undefined,
    };
    void version;
    return later(
      () => ask('inputs', request),
      value => (detail = value),
      SETTLE,
    );
  });
  /** 1 組の列のモデル。学習器（宣言の名前。KAM のモデルは持たない）と、学習した入力（学習の系列）を持つ。 */
  const pairEntry = $derived(view.models.find(m => m.name === pairModel));
  const learners = $derived(pairEntry?.parts ?? []);
  /** 戻したゲートの誤差を、そのゲートが区間で動いた幅（最大 − 最小）に対する % で書いた文字。 */
  const share = (e: { rmse: number | null; range: number } | undefined) => (!e || e.rmse === null || e.range === 0 ? '—' : `${((e.rmse / e.range) * 100).toFixed(1)} %`);

  /** 線を描く形にする。原系でない線（置換系）は破線。 */
  const traces = (lines: Line[]): Trace[] => lines.map(l => ({ ...l, dashed: !l.label.startsWith('原系') }));
  /** 発火の帯でマウスを置いた発火と、図の中の横の位置 [px]。 */
  let picked = $state<{ spike: SpikeMark; x: number } | null>(null);
  let rowWidth = $state(0);

  /** 掃引の点 k で描く発火（元のモデルと、発散していない重ねた列）。名前は膜電位の線と同じ。 */
  function trainsAt(r: InputsReply, k: number): { label: string; train: SpikeTrain }[] {
    const found = [{ label: '元のモデル', train: r.spikes.original[k] }];
    for (const c of r.columns) if (!r.points[k].diverged.includes(c.model)) found.push({ label: c.model, train: r.spikes.columns[c.model]?.[k] });
    return found.filter(t => t.train);
  }

  /** 吹き出しの表の行。マウスを置いた発火と同じ番号の、線ごとの AP の特徴量（列が 1 本なら元のモデルとの差も）。 */
  function spikeRows(trains: { label: string; train: SpikeTrain }[], index: number): { key: string; values: string[] }[] {
    return Object.keys(trains[0]?.train.features ?? {}).map(key => {
      const values = trains.map(t => t.train.features[key]?.[index] ?? null);
      const [o, m] = values;
      return { key, values: [...values.map(summaryValue), ...(values.length === 2 ? [summaryValue(o === null || m === null ? null : o - m)] : [])] };
    });
  }

  /** 掃引の値と Γ のヒートマップ。行が重ねた列（凡例の順）、列が掃引の値で、マスの色と数字が Γ。Γ は 1 が上限で、色は −1〜1 に固定する（0 が偶然と同じ）。
   * 目安 line 以上の数字は太字、決まらないマスは「—」、選んでいる点の列は枠で囲む。 */
  /** 行の名前に付ける印：当てると外れる行は ✕、当てると戻る行は ＋。重ねている行は ●、詳しく見ている行は ◉。 */
  const MARK = { out: '✕ ', in: '＋ ' } as const;
  /** 行の名前の頭の印を外す（押したモデルの名前を読むとき）。 */
  const unmarked = (text: string) => text.replace(/^[✕＋●◉ ]+/u, '');
  function gammaChart({ width }: Size, points: GammaPoint[], rows: string[], xs: number[], xLabel: string, line: number, onPick: (model: string) => void, pending: Map<string, 'out' | 'in'> = new Map(), overlaid: string[] = [], focused = ''): Element {
    const prefix = (m: string) => (pending.has(m) ? MARK[pending.get(m)!] : '') + (m === focused ? '◉ ' : overlaid.includes(m) ? '● ' : '');
    if (rows.length === 0) return Object.assign(document.createElement('p'), { className: 'note', textContent: '条件に合うモデルが無い。' });
    const cells = points.map(p => ({ ...p, label: p.gamma === null ? '—' : p.gamma.toFixed(2), faded: pending.has(p.model) ? 0.2 : 1 }));
    /** 行の名前の幅 [px]。一番長い名前（印 ✕・＋ の分も）が欠けないよう、文字数から見積もる。 */
    const labelWidth = 24 + 7 * Math.max(...rows.map(m => m.length + prefix(m).length));
    const chart = Plot.plot({
      ...PLOT_BASE,
      width: Math.min(Math.max(320, width), labelWidth + 10 + xs.length * 90),
      height: 40 + rows.length * (rows.length > 12 ? 20 : 28),
      marginLeft: labelWidth,
      marginBottom: 36,
      x: { domain: xs, ...axis(xLabel) },
      y: { domain: rows, label: null, tickFormat: (m: string) => prefix(m) + m },
      color: { type: 'diverging', scheme: 'RdBu', domain: [-1, 1], pivot: 0, clamp: true, legend: true, label: 'Γ' },
      marks: [
        Plot.cell(cells, { x: 'x', y: 'model', fill: d => d.gamma ?? undefined, fillOpacity: 'faded', inset: 1, tip: true, title: d => `${d.model}\n${xLabel} ${d.x}、Γ ${d.label}` }),
        Plot.cell(
          cells.filter(d => d.gamma === null),
          { x: 'x', y: 'model', fill: PALETTE.line, fillOpacity: 'faded', inset: 1 },
        ),
        ...[false, true].map(bold =>
          Plot.text(
            cells.filter(d => (d.gamma !== null && d.gamma >= line) === bold),
            { x: 'x', y: 'model', text: 'label', fontSize: 11, fontWeight: bold ? 'bold' : 'normal', fillOpacity: 'faded', fill: d => (d.gamma !== null && Math.abs(d.gamma) > 0.6 && d.faded === 1 ? 'white' : PALETTE.ink) },
          ),
        ),
      ],
    });
    // 行の名前かマスを押したら、そのモデルを下のカードで選ぶ（マスは吹き出しが指している点の値 chart.value から）
    chart.querySelectorAll('[aria-label="y-axis tick label"] text').forEach(t => ((t as SVGElement).style.cursor = 'pointer'));
    chart.addEventListener('click', event => {
      const tick = (event.target as Element).closest('[aria-label="y-axis tick label"] text');
      const model = (tick?.textContent ? unmarked(tick.textContent) : undefined) ?? (chart as Element & { value?: { model?: string } }).value?.model;
      if (model && rows.includes(model)) onPick(model);
    });
    return chart;
  }

  /** 比べのヒートマップで押したモデルを、重ねる列に足すか外す。足したときは詳しく見るモデルにもする。 */
  function pickModel(model: string): void {
    const models = choose(pickable, overlayPicked).models;
    const adding = !models.includes(model);
    overlayPicked = toggleAll(models, [model], adding);
    if (adding) chosen = model;
  }

  /** 膜電位の図の高さ [px]。注入電流の図（stimulusChart）は軸を持たずにこの真上に詰める。 */
  const VOLTAGE_HEIGHT = 260;
</script>

{#snippet picker(choice: Choice, title: string, set: (models: string[]) => void)}
  {@const flip = (match: (p: Pickable) => boolean, on: boolean) => set(toggleAll(choice.models, choice.state(match).all, on))}
  <fieldset class="control flex-[2]">
    <legend>{title}：減らした状態の数と群分け</legend>
    {#each choice.rows as row (row.n)}
      {@const whole = choice.state(p => p.reduced === row.n)}
      <div class="flex-nowrap items-start gap-x-3">
        <label class="w-10 shrink-0 font-semibold"><input type="checkbox" checked={whole.checked} indeterminate={whole.indeterminate} onchange={e => flip(p => p.reduced === row.n, e.currentTarget.checked)} /> {row.n}</label>
        <div class="flex flex-wrap gap-x-3 gap-y-1">
          {#each row.keys as key (key)}
            {@const one = choice.state(p => pairKey(p) === key)}
            <label class="flex items-center gap-1.5 text-sm"><input type="checkbox" checked={one.checked} indeterminate={one.indeterminate} onchange={e => flip(p => pairKey(p) === key, e.currentTarget.checked)} /> <span class="font-mono">{key.split('|')[1]}</span></label>
          {/each}
        </div>
      </div>
    {/each}
  </fieldset>
  <fieldset class="control">
    <legend>{title}：仕方</legend>
    <div>
      {#each choice.methods as m (m)}
        {@const one = choice.state(p => p.method === m)}
        <label><input type="checkbox" checked={one.checked} indeterminate={one.indeterminate} onchange={e => flip(p => p.method === m, e.currentTarget.checked)} /> <span class="font-mono">{m}</span></label>
      {/each}
    </div>
  </fieldset>
  <p class="note w-full !m-0">選んでいる列 {choice.models.length} 本。</p>
{/snippet}

{#if typeof reply === 'string'}
  <p class="note">{reply}</p>
{:else if !reply}
  <p class="note">読み込み中</p>
{:else}
  {@const r = reply}
  {@const k = Math.max(0, Math.min(selection.point, r.points.length - 1))}
  {@const labels = ['元のモデル', ...r.columns.map(c => c.model)]}
  {@const guides = [{ label: '刺激', tone: 'muted' as const, x: r.input.stimulus }]}
  {@const currents = r.points.map(p => ({ label: 'I_ext', points: p.current }))}
  {@const voltages = r.points.map(p => p.voltages.map(v => ({ label: v.model ?? '元のモデル', points: v.points, dashed: v.model !== null })))}
  <table>
    <tbody>
      <tr
        ><th>電流</th><td
          >{r.input.spec.current_type}・刺激 {r.input.spec.stim}・{Object.entries(r.input.spec.current_params)
            .map(([key, v]) => `${key} ${v}`)
            .join('・')}</td
        ></tr
      >
      <tr><th>掃引</th><td>{r.input.param ? `${r.input.param} = ${r.input.values.join(', ')}` : '単発'}</td></tr>
      <tr><th>元のモデル</th><td>{r.input.spec.target}・置き換える区画 {r.input.replaceTargets.join('・')}</td></tr>
      {#if r.input.trained.length > 0}
        <tr
          ><th>学習データ</th><td
            >この入力の元のモデルを学習データにしたモデル：{#each r.input.trained as name, i (name)}{#if i > 0}・{/if}<span class="font-mono">{name}</span>{/each}</td
          ></tr
        >
      {/if}
    </tbody>
  </table>

  <Card kicker="比べ" title="元の発火を保つか" subtitle={`${r.comp}。回し終えたモデル × 与えた電流の、発火の時刻の一致 Γ（1 で完全一致、0 で偶然と同じ）。条件でモデルを間引く`}>
    {#snippet controls()}
      {#if typeof scores === 'object'}
        {@const top = criterionTop(scores)}
        {@const c = thinning.criterion ?? top}
        {@const counts = [...new Set(scores.columns.map(c => c.reduced))].sort((x, y) => x - y)}
        {@const shownCounts = thinning.reduced ?? counts}
        <div class="flex w-full flex-wrap items-end gap-x-6 gap-y-3">
        <label class="control"
          ><span>掃引の全部の点で Γ ≥ <output class="whitespace-nowrap">{thinning.gamma <= -1 ? '間引かない' : thinning.gamma.toFixed(2)}</output></span>
          <input type="range" min="-1" max="1" step="0.05" bind:value={thinning.gamma} /></label
        >
        <label class="control"
          ><span>KAM の式(10)の左辺 ≤ <output class="whitespace-nowrap">{c >= top ? '間引かない' : c.toFixed(2)}</output></span>
          <input type="range" min="0" max={top} step="0.01" value={c} oninput={e => (thinning.criterion = Number(e.currentTarget.value))} /></label
        >
        <fieldset class="control">
          <legend>減らした状態の数</legend>
          <div>
            {#each counts as n (n)}
              <label><input type="checkbox" checked={shownCounts.includes(n)} onchange={e => (thinning.reduced = toggleAll(shownCounts, [n], e.currentTarget.checked))} />{n}</label>
            {/each}
          </div>
        </fieldset>
        </div>
      {/if}
      {#if pickable.length > 0}
        <div class="flex w-full flex-wrap items-start gap-x-6 gap-y-3">{@render picker(choose(pickable, overlayPicked), '下で重ねるモデル', models => (overlayPicked = models))}</div>
        <label class="control w-full"
          ><span>下で詳しく見るモデル（1 組・model）</span> <select value={pairModel} onchange={e => (chosen = e.currentTarget.value)}>
            {#each overlay as model (model)}<option value={model}>{model}</option>{/each}
          </select></label
        >
      {/if}
    {/snippet}
    {#if typeof scores === 'string'}
      <p class="note">読めなかった：{scores}</p>
    {:else if done.length === 0}
      <p class="note">この入力で回し終えた列がまだ無い。</p>
    {:else if !scores}
      <p class="note">読み込み中</p>
    {:else}
      {@const s = scores}
      {@const curves = gammaCurves(s)}
      {@const xs = [...new Set(curves.map(p => p.x))]}
      {@const xLabel = s.input.param ? `${s.input.param} (${s.input.unit})` : '点'}
      {@const now = keptBy(s, applied)}
      {@const next = keptBy(s, thinning)}
      {@const pending = new Map<string, 'out' | 'in'>([...now.filter(m => !next.includes(m)).map(m => [m, 'out'] as const), ...next.filter(m => !now.includes(m)).map(m => [m, 'in'] as const)])}
      {@const outs = [...pending.values()].filter(v => v === 'out').length}
      {@const ins = pending.size - outs}
      {@const rows = s.columns.map(c => c.model).filter(m => now.includes(m) || next.includes(m))}
      <div class="not-prose flex flex-wrap items-center gap-3">
        <p class="note !m-0">{now.length} / {s.columns.length} 本を出している。{pending.size === 0 ? '' : `条件を当てると ${[outs > 0 ? `${outs} 本（✕）が外れ` : '', ins > 0 ? `${ins} 本（＋）が戻る` : ''].filter(Boolean).join('、')}。`}</p>
        <button type="button" class="rounded-md border border-line px-3 py-1 text-sm disabled:opacity-40" disabled={pending.size === 0} onclick={() => (applied = $state.snapshot(thinning))}>条件を当てる</button>
        <button type="button" class="rounded-md border border-line px-3 py-1 text-sm disabled:opacity-40" disabled={pending.size === 0} onclick={() => (thinning = $state.snapshot(applied))}>操作欄を戻す</button>
      </div>
      <div
        {@attach plot(size =>
          gammaChart(
            size,
            curves.filter(p => rows.includes(p.model)),
            rows,
            xs,
            xLabel,
            measures.gammaLine,
            pickModel,
            pending,
            overlay,
            pairModel,
          ),
        )}
      ></div>
    {/if}
    {#snippet info()}
      <p>物差しは、発火が一致したとみなす幅 Δ = ±{measures.coincidenceWindow} ms（宣言の config/measures.json）と、発火の時刻まで合うとみなす線 Γ ≥ {measures.gammaLine}。</p>
      <p>行が回し終えたモデル（宣言の順）、列が掃引の値で、マスの色と数字が Γ。Γ の上限は 1 で、色は −1〜1 に固定し（青が 1、白が 0 で偶然と同じ、赤が負）、Γ の目安以上の数字を太字にする。決まらないマスは灰色の「—」。モデルを選ぶ操作はこのカードにまとめる。モデルの名前かマスを押すと、そのモデルを下で重ねるモデルに足す（選んでいれば外す）。足したときは下で詳しく見るモデルにもする。下で重ねるモデルと詳しく見るモデルは、当てた条件で残ったモデルからだけ選ぶ（外れたモデルは下の図からも消える）。名前の頭の ● は重ねているモデル、◉ は詳しく見ているモデル。</p>
      <p>操作欄の条件は動かしただけでは当たらず、当てると外れる行に ✕、戻る行に ＋ を付けて薄く描く。「条件を当てる」で実際に間引き、「操作欄を戻す」で今当てている条件に操作欄を戻す。既定は Γ ≥ 0 を当てた状態。Γ のスライダーは、掃引の全部の点で Γ が値以上のモデルだけを残す（左端は間引かない）。どちらも発火しない点は満たすとみなし、モデルが発散した点は満たさない。減らした状態の数のチェックは、その数のモデルだけを出す（群ごとのゲートの数から潜在の本数を引いて足し、膜電位へ吸収したゲートの数を加えたもの）。KAM の式(10)のスライダーは（右端は間引かない）、群分けの式(10)の左辺（Kepler 1992。群の緩和の速さ k_i の重み付き平均からの各ゲートのずれの最大を、速さの和で割ったもの。群が複数あれば最大）が値以下のモデルだけを残す。式(10)は群分けだけで決まり、仕方に依らない。</p>
    {/snippet}
  </Card>

  <div id="input-response" class="scroll-mt-4">
    <Card kicker="入力と応答" title="注入電流と膜電位" subtitle={`${r.comp}。上から電流、膜電位とその発火（縦線にマウスを置くと特徴量）、選んだ点の発火の数と Γ の各項。膜電位の縦軸は掃引の全点で揃える（元のモデルが発散した点は外す）`}>
      {#snippet controls()}
        {#if r.points.length > 1}
          <label class="control"
            >{r.input.points[k]}
            <input type="range" min="0" max={r.points.length - 1} step="1" bind:value={selection.point} /></label
          >
        {/if}
        <label class="control"
          >区画 <select bind:value={selection.comp}>
            {#each r.input.comps as name (name)}<option value={name}>{name}</option>{/each}
          </select></label
        >
      {/snippet}
      {#if labels.length > 1}<div {@attach plot(() => seriesLegend(labels))}></div>{/if}
      <div {@attach plot(size => stimulusChart(size, { traces: [currents[k]], xDomain: [0, r.input.duration], yDomain: valueExtent(currents), yLabel: r.input.unit ? `I (${r.input.unit})` : "I", guides }))}></div>
      <div {@attach plot(size => responseChart({ width: size.width, height: VOLTAGE_HEIGHT }, { traces: voltages[k], labels, xDomain: [0, r.input.duration], yDomain: valueExtent(voltages.filter((_, p) => !r.points[p].lost).flat()), xLabel: '時間 (ms)', yLabel: 'V (mV)', guides }))}></div>
      {@const trains = trainsAt(r, k)}
      {@const marks = trains.flatMap(t => t.train.times.map((time, index) => ({ label: t.label, index, t: time })))}
      <div class="relative" bind:clientWidth={rowWidth}>
        <div {@attach plot(size => spikeRowChart(size, { spikes: marks, labels, xDomain: [0, r.input.duration], onPick: p => (picked = p) }))}></div>
        {#if picked}
          {@const p = picked}
          <div class="not-prose pointer-events-none absolute bottom-full z-10 rounded-md border border-line bg-paper px-2 py-1 text-[11px] whitespace-nowrap shadow-md" style:left={`${p.x}px`} style:transform={p.x > rowWidth / 2 ? 'translateX(-100%)' : 'none'}>
            <table class="m-0 [&_td]:px-1.5 [&_td]:py-px [&_td]:text-right [&_td:first-child]:text-left [&_th]:px-1.5 [&_th]:text-right [&_th:first-child]:text-left">
              <thead>
                <tr>
                  <th>#{p.spike.index}・{p.spike.t.toFixed(2)} ms</th>
                  {#each trains as t (t.label)}<th>{t.label}</th>{/each}
                  {#if trains.length === 2}<th>差</th>{/if}
                </tr>
              </thead>
              <tbody>
                {#each spikeRows(trains, p.spike.index) as row (row.key)}
                  <tr
                    ><td>{row.key}</td>{#each row.values as value, i (i)}<td>{value}</td>{/each}</tr
                  >
                {/each}
              </tbody>
            </table>
          </div>
        {/if}
      </div>
      {@const counted = r.columns.map(c => ({ model: c.model, row: r.crossings[c.model]?.[k] }))}
      {@const originalCount =
        typeof scores === 'object'
          ? Object.values(scores.crossings)
              .map(rows => rows[k])
              .find(x => x && !x.diverged)?.count[0]
          : undefined}
      {@const bins = counted.find(c => c.row?.gamma)?.row?.gamma?.bins}
      <table class="mt-3">
        <caption class="text-left text-xs text-subtle">{r.input.points[k]} の発火の数と Γ の各項{bins === undefined ? '' : `（幅 2Δ のビンの数 K = ${bins.toFixed(0)}）`}</caption>
        <thead>
          <tr><th>線</th><th>発火の数 N</th><th>一致した数 N_coinc</th><th>偶然の一致 N_model N_orig / K</th><th>正規化 1 − N_orig / K</th><th>Γ</th></tr>
        </thead>
        <tbody>
          <tr><td>元のモデル</td><td class="font-mono">{r.points[k].lost ? '発散' : (originalCount ?? counted.find(c => c.row)?.row?.count[0] ?? '—')}</td><td></td><td></td><td></td><td></td></tr>
          {#each counted as { model, row } (model)}
            {@const g = row?.gamma}
            <tr
              ><td class="font-mono">{model}</td>{#if !row}<td colspan="5">—</td>{:else if row.diverged}<td colspan="5">発散</td>{:else}<td class="font-mono">{row.count[1]}</td><td class="font-mono">{g ? g.matched : '—'}</td><td class="font-mono">{g ? g.expected.toFixed(2) : '—'}</td><td class="font-mono">{g ? g.normalization.toFixed(3) : '—'}</td><td class="font-mono">{g ? g.value.toFixed(2) : '—'}</td>{/if}</tr
            >
          {/each}
        </tbody>
      </table>
      {#if counted.length === 0}<p class="note">重ねる列を選ぶと、その列の発火の数と Γ の各項が出る。</p>{/if}
      {#snippet info()}
        <p>発火の数は膜電位が 0 mV を上向きに横切った回数（発火の帯は eFEL で数えるので食い違うことがある）。Γ = (N_coinc − N_model N_orig / K) / ((N_orig + N_model) / 2) / (1 − N_orig / K)（Kistler et al. 1997 の式 (4.1)）。N_coinc は元の発火の ±Δ 以内に置換系も発火した数、K は系列の長さを幅 2Δ で割ったビンの数で、N_model N_orig / K は発火の時刻が無関係なときに偶然一致する数。どちらも発火しない点と、どちらかが発散した点では Γ は決まらない。</p>
        <p>重ねるモデルと詳しく見るモデルは、上の「元の発火を保つか」のカードで選ぶ。</p>
      {/snippet}
    </Card>
  </div>

  <Card kicker="データ" title="元のモデルの波形" subtitle={`${r.input.spec.target} を置き換えずに回した run。${r.input.points[k]}。${r.input.trained.length > 0 ? `この入力は ${r.input.trained.join('・')} の学習データ。` : ''}上から注入電流、区画ごとの膜電位、内部電流、ゲート、ゲートでない状態`}>
    {#snippet controls()}
      {#if r.points.length > 1}
        <label class="control"
          >{r.input.points[k]}
          <input type="range" min="0" max={r.points.length - 1} step="1" bind:value={selection.point} /></label
        >
      {/if}
      <fieldset class="control basis-full">
        <legend>出す区画</legend>
        <div>
          {#each r.input.comps as name (name)}
            <label><input type="checkbox" checked={comps.includes(name)} onchange={e => (compsPicked = toggleAll(comps, [name], e.currentTarget.checked))} />{name}</label>
          {/each}
        </div>
      </fieldset>
    {/snippet}
    <figure>
      <figcaption>注入電流 <small>{r.input.spec.stim ?? 'soma'} に注入</small></figcaption>
      <div {@attach plot(size => lineChart(size, { traces: [currents[k]], xDomain: [0, r.input.duration], xLabel: '時間 (ms)', yLabel: r.input.unit ? `I (${r.input.unit})` : "I" }))}></div>
    </figure>
      {@const w = typeof detail === 'object' ? detail.whole : null}
      {#if comps.length === 0}
        <p class="note">出す区画を選ぶと出る。</p>
      {:else if !w}
        <p class="note">{typeof detail === 'string' ? `読めなかった：${detail}` : '波形を読んでいる。'}</p>
      {:else}
        <figure>
          <figcaption>膜電位 V <small>{r.input.points[k]}</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: w.voltage, xDomain: [0, r.input.duration], xLabel: '時間 (ms)', yLabel: '膜電位 (mV)' }))}></div>
        </figure>
        {#if w.internal.length > 0}
          <figure>
            <figcaption>内部電流 I_internal <small>隣の区画との結合電流。刺激した区画は注入電流も含む</small></figcaption>
            <div {@attach plot(size => lineChart(size, { traces: w.internal, xDomain: [0, r.input.duration], xLabel: '時間 (ms)', yLabel: 'I_internal (µA/cm²)' }))}></div>
          </figure>
        {/if}
        <figure>
          <figcaption>ゲート <small>開いている割合（0〜1）</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: w.gates, xDomain: [0, r.input.duration], xLabel: '時間 (ms)', yLabel: 'ゲート' }))}></div>
        </figure>
        {#each w.states as state (state.label)}
          <figure>
            <figcaption>{state.label} <small>ゲートでない状態（Traub の XI は Ca 濃度）</small></figcaption>
            <div {@attach plot(size => lineChart(size, { traces: [state], xDomain: [0, r.input.duration], xLabel: '時間 (ms)', yLabel: state.label }))}></div>
          </figure>
        {/each}
      {/if}
    {#snippet info()}
      <p>置き換える前の元の式のまま回した run の、区画ごとの値をそのまま描く。上の「入力と応答」の元のモデルの線と同じ run。学習の系列（fit. で始まる入力）では、これが学習器の学習データそのもので、学習した区画の群のゲートの軌道と膜電位が学習に使われる。</p>
      <p>内部電流は隣の区画との結合電流（注入した区画では注入電流も含む）。1 区画のネットでは隣が無いので注入電流だけになる。掃引の点は上のカードと共有する。</p>
    {/snippet}
  </Card>

  {#if done.length > 0 && overlay.length === 0}
    <p class="note">1 組は、入力と応答で重ねている列から選ぶ。{pickable.length === 0 ? '当てた条件で残った列が無いので、上で条件を緩める。' : '上で列を重ねると出る。'}</p>
  {:else if done.length > 0}
    {@const pair = typeof detail === 'object' ? detail.pair : null}
    {@const lost = r.points[k]?.lost ?? false}
    {@const ready = pair && pair.model === pairModel && !lost ? pair : null}
    {@const scope = `${pairModel}、${r.comp}、${r.input.points[k]}`}
    {@const onTrain = pairEntry ? r.input.trained.includes(pairEntry.name) : false}
    <Card kicker="1 組" title="置き換えた区画は、どこで元からずれるか" subtitle={`${scope}。${onTrain ? '学習データの上' : '学習に無い入力の上'}。潜在ごとに z と、その直下に学習した式の傾き。下に圧縮`}>
      {#snippet controls()}
        {#if ready}
          {@const z = ready.zoom}
          {@const zw = z[1] - z[0]}
          <label class="control"
            >表示の幅 <select value={ZOOMS.find(w => Math.abs(w - zw) < 1e-6) ?? zw} onchange={e => (zoom = [z[0], z[0] + Number(e.currentTarget.value)])}>
              {#each ZOOMS as w (w)}<option value={w}>{w} ms</option>{/each}
            </select></label
          >
          <label class="control grow"
            >始まり <output>{z[0].toFixed(1)} ms</output>
            <input type="range" min="0" max={Math.max(0, r.input.duration - zw)} step={zw / 10} value={z[0]} oninput={e => (zoom = [Number(e.currentTarget.value), Number(e.currentTarget.value) + zw])} /></label
          >
        {/if}
      {/snippet}
      {#if typeof detail === 'string'}
        <p class="note">読めなかった：{detail}</p>
      {:else if lost}
        <p class="note">この点（{r.input.points[k]}）では元のモデル自身が発散しているので、比べない。上のカードで別の点を選ぶ。</p>
      {:else if !ready}
        <p class="note">潜在空間を読んでいる。</p>
      {:else if Object.keys(ready.latents).length === 0}
        <p class="note">{r.comp} は置き換えていないので、潜在は無い。上のカードの「区画」で置き換えた区画（{r.input.replaceTargets.join('・')}）を選ぶ。</p>
      {:else}
        {@const z = ready.zoom}
        {@const slopes = ready.slopes}
        {#each Object.keys(ready.latents) as name (name)}
          {@const lines = slopes?.lines[name]}
          {@const error = slopes?.error.find(e => e.latent === name)}
          <h4 class="font-mono">{name}</h4>
          <div class="not-prose grid items-start gap-4 lg:grid-cols-[2fr_1fr]">
            <figure>
              <figcaption>z の時間変化 <small>実線：元のモデル（射影）、破線：置換系を回した z</small></figcaption>
              <div {@attach plot(size => lineChart(size, { traces: traces(ready.latents[name]), xDomain: z, xLabel: '時間 (ms)', yLabel: name }))}></div>
            </figure>
            <figure>
              <figcaption>(V, z) 平面 <small>全区間。時刻を消した軌道の形</small></figcaption>
              <div {@attach plot(size => pathChart(size, traces(ready.phases[name] ?? []), '膜電位 V (mV)', name, ready.sameScale))}></div>
            </figure>
            {#if lines}
              {@const miss = error && error.scale > 0 ? `${((error.rmse / error.scale) * 100).toFixed(0)} %` : '—'}
              <figure>
                <figcaption>学習した式は z の傾きを当てているか <small>実線：元のモデルの z の傾き、破線：同じ時刻の元の状態を学習した式に入れて返ってきた傾き。式の誤差 {miss}（全区間のずれ ÷ 実線の標準偏差）</small></figcaption>
                <div {@attach plot(size => lineChart(size, { traces: lines.map(l => ({ ...l, label: l.label === '正解' ? '元のモデルの z の傾き' : '学習した式が返す傾き', dashed: l.label !== '正解' })), xDomain: z, xLabel: '時間 (ms)', yLabel: 'dz/dt（潜在の単位 / ms）' }))}></div>
              </figure>
            {/if}
          </div>
        {/each}
        {#if !slopes}
          <p class="note">{r.comp} は膜電位まで同定する形なので、右辺の傾きは比べない。</p>
        {/if}

        <h4>圧縮で元のゲートに戻せるか</h4>
        {#if ready.rebuilt.length === 0}
          <p class="note">{learners.length === 0 ? `${pairModel} は KAM で学習器を持たないので、この段は無い。` : `${r.comp} は置き換えていないので、この段は無い。`}</p>
        {:else}
          <figure>
            <figcaption>群のゲートの時間変化 <small>実線：元のゲート、破線：列の圧縮器で z に落として戻したゲート</small></figcaption>
            <div style:--plot-height="260" {@attach plot(size => rebuiltChart(size, ready.rebuilt, ready.order, z))}></div>
          </figure>
          <table>
            <thead><tr><th>ゲート</th><th>元のゲートが動く幅（最大 − 最小）</th><th>戻したゲートとのずれ（RMSE）</th><th>ずれ ÷ 動く幅</th></tr></thead>
            <tbody>
              {#each ready.errors as e (e.gate)}
                <tr><td class="font-mono">{e.gate.toLowerCase()}</td><td class="font-mono">{summaryValue(e.range)}</td><td class="font-mono">{summaryValue(e.rmse)}</td><td class="font-mono">{share(e)}</td></tr>
              {/each}
            </tbody>
          </table>
          {#if pairEntry?.train && !onTrain}
            <p class="note">学習データの上の同じ誤差は、学習した入力 <span class="font-mono">{pairEntry.train}</span> を入力の切り替えで選び、同じ列を見る。</p>
          {/if}
        {/if}
      {/if}
      {#snippet info()}
        <p>元のモデルの z は、元のモデルのゲートをこの列の圧縮器で潜在へ写したもの（射影）で、生データではない。図はどれも同じ時間の範囲を描く（最初は最初の発火の少し前から 50 ms）。</p>
        <p>z の時間変化の破線は、置換系を最初から回したときの z。ずれには、圧縮で消えた分、右辺の誤差、膜電位が違うことの跳ね返り、発火の時刻のずれの積み重ねが全部混ざる。発火する系では最後のものが大きい。(V, z) 平面は時刻を消すので、時刻のずれを除いた軌道の形を比べられる。{ready?.sameScale ? 'KAM の z は等価電位（mV）なので、縦横を同じ縮尺で描く。' : ''}</p>
        <p>その直下の傾きの図は、置換系を回さず、各時刻の元のモデルの状態をそのまま学習した式（右辺）に入れ、返ってきた dz/dt を元のモデルの z の傾きと比べる。ずれが積み重ならないので、式そのものの誤差だけが見える。上の z がずれ始めた時刻に、ここも外れているかを縦に見比べる。式の誤差は、選んだ点の全区間のずれ（RMSE）を元のモデルの z の傾きの標準偏差で割ったもの。式に渡すゲートは z から戻すので下の圧縮の誤差も入り、元のモデルの傾きが (z, V) だけでは決まらないこともある。</p>
        <p>圧縮の図は、z に落として decoder で戻したゲート。表の誤差は、選んだ点の全区間での戻したゲートと元のゲートの差（RMSE）を、そのゲートが区間で動いた幅（最大 − 最小）で割った %。ゲートごとに動く幅が違うので、ずれを幅で割った最後の列でゲートどうしを比べる。式をどれだけうまく決めても、置換系のゲートはこれより元に近づけない。学習した入力の上の表より大きければ、圧縮器は学習した軌道の外で外れている。</p>
      {/snippet}
    </Card>
  {/if}

  <details>
    <summary class="cursor-pointer">この入力で回した run <small class="text-muted-foreground">元のモデル {r.input.original.length} 点と、置き換えた列 {done.length} / {pairs.length} 本</small></summary>
    <table>
      <thead><tr><th>モデル</th><th>状態</th></tr></thead>
      <tbody>
        {#each r.input.original as o, p (o.run)}
          <tr><td>元のモデル <small>{r.input.points[p]}</small></td><td>{o.state}・<code>{o.run}</code></td></tr>
        {/each}
        {#each pairs as p (p.model)}
          <tr>
            <td><span class="font-mono">{p.model}</span></td>
            <td>{p.state}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </details>
{/if}
