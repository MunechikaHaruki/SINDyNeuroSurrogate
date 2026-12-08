<!-- 入力 1 本の部品。実験のページが inputs のタブに置く。実験の系列 1 つ（runs/inputs/<入力>/ の、元のモデルと置き換えた列の run）で、問い「この入力で、置換系は元の発火を保つか」を、全体のざっくりした値（タブの上の比べのカード ./compare.svelte。区画と、重ねるモデルと、詳しく見るモデルはそこで選ぶ）から 1 本ずつの詳しい図の順に、上から：
  入力と応答（掃引の点を操作欄で選び、比べのカードで選んだ区画とモデルを重ねて、注入電流、同じ時間軸の膜電位、発火の帯、その点の発火の数と Γ の各項）、
  元のモデルの波形（データそのもの。掃引の点と区画を操作欄で選び、注入電流と、区画ごとの膜電位・内部電流・ゲート・ゲートでない状態。最初は注入する区画と置き換える区画。学習の系列なら学習データの実態）、
  1 組（比べのカードで選んだ詳しく見るモデル 1 本の、同じ時間の範囲で、どこで元からずれるか）。中身は縮約の系統で分かれ、ここは系統の中身を知らずに部品を置くだけ：
  学習した縮約は ./inputs/learned.svelte（z と (V, z) 平面、学習した式の傾き、圧縮で戻したゲート）、KAM は ./inputs/kam.svelte（等価電位。Kepler 1992 の図 2）。
  学習の系列（モデルが学習した入力。元のモデルの run が学習データ）もほかの入力と同じ図で見せ、見出しの表に学習データにしたモデルを出す。
  線は計算する機械の inputs の口が全点を一度に返し、縦軸は全点で揃える。1 組と全区画の図は選んだ点だけを別に頼む。その入力で回した run の一覧は畳んで下に置く。 -->
<script lang="ts">
  import type { ExperimentView } from '../../../shared/api/experiments.ts';
  import type { InputsReply, SpikeTrain } from '../../../shared/api/inputs.ts';
  import type { Window } from '../../../shared/api/common.ts';
  import KamPair from './inputs/kam.svelte';
  import LearnedPair from './inputs/learned.svelte';
  import GroupGates from './inputs/groups.svelte';
  import Zoom from './inputs/zoom.svelte';
  import { isSteadySweep, rateCurves } from '../../lib/draw/rate.ts';
  import { SERIES } from '../../lib/draw/palette.ts';
  import { plot } from '../../lib/draw/plot.ts';
  import { later, SETTLE } from '../../lib/app/selection.svelte.ts';
  import { ask } from '../../lib/app/api.ts';
  import { lineChart, responseChart, seriesLegend, spikeRowChart, stimulusChart, valueExtent, type SpikeMark } from '../../lib/draw/charts.ts';
  import Card from '../../lib/draw/Card.svelte';
  import { summaryValue } from '../../lib/draw/text.ts';

  let {
    view,
    input,
    version,
    comp,
    overlay,
    focused,
  }: {
    view: ExperimentView;
    input: string;
    version: number;
    /** 区画と、重ねるモデルと、詳しく見るモデル。どれも比べのカード（./compare.svelte）で選んだもの。区画の undefined はこの入力の既定。 */
    comp: string | undefined;
    overlay: string[];
    focused: string;
  } = $props();

  /** この入力を回す組（宣言の順）。 */
  const pairs = $derived(view.pairs.filter(p => p.input === input));
  /** 回し終えた列のモデル。 */
  const done = $derived(pairs.filter(p => p.state === 'done').map(p => p.model));
  /** 重ねる列と 1 組の列。選んだモデルのうち、この入力で回し終えたものだけ（比べの表は全部の系列のモデルを並べるので、この入力ではまだのものもある）。
   * 実験を読み直しても中身が同じなら頼み直さないよう、並びは文字の鍵を挟んで持つ。 */
  const overlaidKey = $derived(overlay.filter(m => done.includes(m)).join('\n'));
  const overlaid = $derived(overlaidKey ? overlaidKey.split('\n') : []);
  const pairModel = $derived(done.includes(focused) ? focused : '');
  /** 並びに値をまとめて入れるか外す。 */
  const toggleAll = <T,>(list: T[], values: T[], on: boolean): T[] => [...list.filter(v => !values.includes(v)), ...(on ? values : [])];

  /** 掃引の点の番号。答えが来るまで（-1）は決めず、別の入力の答えが来たら最後の点（いちばん強い入力）にする。 */
  let point = $state(-1);

  /** 実験の id。実験を読み直すたびに（同じ実験なら）変わらない。 */
  let viewId = $derived(view.id);
  /** 入力の答え。入力を替えても、新しい答えが届くまで前の答えを残す（空にするとページが縮み、上の比べを見ている表示位置が飛ぶ）。 */
  let reply = $state.raw<InputsReply | string>();
  $effect(() => {
    const request = { experiment: viewId, input, comp, models: overlaid, window: fetched };
    void version;
    return later(
      () => ask('inputs', request),
      value => {
        const before = typeof reply === 'object' ? reply.input.name : undefined;
        if (typeof value !== 'string' && (value.input.name !== before || point < 0 || point >= value.points.length)) point = value.points.length - 1;
        reply = value;
      },
    );
  });

  /** タブの図の時間の範囲。選ぶ前（undefined）は入力の全体。どの図も、届いた線をこの範囲で手元で広げるだけ。入力を替えたら全体に戻す。 */
  let range = $state<Window | undefined>();
  /** 計算する機械に線を間引かせた範囲（window と 1 組の zoom）。undefined は入力の全体。「この範囲で間引き直す」でだけ range に合わせる。 */
  let fetched = $state<Window | undefined>();
  $effect.pre(() => {
    void input;
    range = undefined;
    fetched = undefined;
  });
  /** 元のモデルの波形に出す区画。選ぶ前（undefined）は、注入する区画と置き換える区画。 */
  let compsPicked = $state<string[] | undefined>();
  $effect.pre(() => {
    void input;
    compsPicked = undefined;
  });
  const comps = $derived.by(() => {
    if (compsPicked) return compsPicked;
    if (typeof reply !== 'object') return [];
    const { spec, replaceTargets, comps: all } = reply.input;
    return all.filter(c => c === (spec.stim ?? 'soma') || replaceTargets.includes(c));
  });
  /** 選んだ点の 1 組と全区画の図。点を動かしている間は頼まず、止まってから頼む。 */
  let detail = $state.raw<InputsReply | string>();
  $effect(() => {
    if (typeof reply !== 'object' || reply.input.name !== input || point < 0) return;
    const request = {
      experiment: viewId,
      input,
      comp,
      models: pairModel ? [pairModel] : [],
      waves: false,
      window: fetched,
      pair: pairModel ? { model: pairModel, point, zoom: fetched ?? [0, reply.input.duration] } : undefined,
      whole: comps.length > 0 ? { point, comps: [...comps] } : undefined,
    };
    void version;
    return later(
      () => ask('inputs', request),
      value => (detail = value),
      SETTLE,
    );
  });
  /** 入力と応答のカードで隠している線（元のモデルとモデルの名前）。手元で隠すだけで頼み直さない。入力か重ねるモデルを替えたら全部出す。 */
  let hidden = $state<string[]>([]);
  $effect.pre(() => {
    void input;
    void overlaid;
    hidden = [];
  });
  /** 1 組の枠の直前の高さ [px]。読んでいる間はこの高さを残す。 */
  let pairHeight = $state(0);
  /** 1 組の列のモデル。学習器（宣言の名前）と、学習した入力（学習の系列）を持つ。 */
  const pairEntry = $derived(view.models.find(m => m.name === pairModel));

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

  /** 膜電位の図の高さ [px]。注入電流の図（stimulusChart）は軸を持たずにこの真上に詰める。 */
  const VOLTAGE_HEIGHT = 260;
</script>

{#if typeof reply === 'string'}
  <p class="note">{reply}</p>
{:else if !reply}
  <p class="note">読み込み中</p>
{:else}
  {@const r = reply}
  {@const shown = range ?? ([0, r.input.duration] as Window)}
  {@const k = Math.max(0, Math.min(point, r.points.length - 1))}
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

  <div class="not-prose sticky top-0 z-10 flex flex-wrap items-end gap-x-6 gap-y-2 rounded-md border border-line bg-paper px-3 py-2">
    <Zoom zoom={shown} duration={r.input.duration} onZoom={w => (range = w)} whole />
    <button
      type="button"
      class="rounded-md border border-line px-3 py-1 text-sm disabled:opacity-40"
      disabled={(fetched ?? [0, r.input.duration]).every((v, i) => Math.abs(v - shown[i]!) < 1e-6)}
      onclick={() => (fetched = [...shown] as Window)}>この範囲で間引き直す</button
    >
    <p class="note !m-0">下の図はみなこの範囲を描く。線は{fetched ? `${fetched[0].toFixed(1)}〜${fetched[1].toFixed(1)} ms` : '全体'}を間引いたもの。</p>
  </div>

  <div id="input-response" class="scroll-mt-4">
    <Card kicker="入力と応答" title="注入電流と膜電位" subtitle={`${r.comp}。上から電流、膜電位とその発火（縦線にマウスを置くと特徴量）、選んだ点の発火の数と Γ の各項。膜電位の縦軸は掃引の全点で揃える（元のモデルが発散した点は外す）`}>
      {#snippet controls()}
        {#if r.points.length > 1}
          <label class="control"
            >{r.input.points[k]}
            <input type="range" min="0" max={r.points.length - 1} step="1" bind:value={point} /></label
          >
        {/if}
        {#if labels.length > 1}
          <fieldset class="control">
            <legend>出す線</legend>
            {#each labels as label (label)}
              <label><input type="checkbox" checked={!hidden.includes(label)} onchange={e => (hidden = toggleAll(hidden, [label], !e.currentTarget.checked))} />{label}</label>
            {/each}
          </fieldset>
        {/if}
      {/snippet}
      {#if labels.length > 1}<div {@attach plot(() => seriesLegend(labels))}></div>{/if}
      <div {@attach plot(size => stimulusChart(size, { traces: [currents[k]], xDomain: shown, yDomain: valueExtent(currents), yLabel: r.input.unit ? `I (${r.input.unit})` : 'I', guides }))}></div>
      <div {@attach plot(size => responseChart({ width: size.width, height: VOLTAGE_HEIGHT }, { traces: voltages[k].filter(t => !hidden.includes(t.label)), labels, xDomain: shown, yDomain: valueExtent(voltages.filter((_, p) => !r.points[p].lost).flat()), xLabel: '時間 (ms)', yLabel: 'V (mV)', guides }))}></div>
      {@const trains = trainsAt(r, k)}
      {@const marks = trains.filter(t => !hidden.includes(t.label)).flatMap(t => t.train.times.map((time, index) => ({ label: t.label, index, t: time })))}
      <div class="relative" bind:clientWidth={rowWidth}>
        <div {@attach plot(size => spikeRowChart(size, { spikes: marks, labels, xDomain: shown, onPick: p => (picked = p) }))}></div>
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
      {@const bins = counted.find(c => c.row?.gamma)?.row?.gamma?.bins}
      <table class="mt-3">
        <caption class="text-left text-xs text-subtle">{r.input.points[k]} の発火の数と Γ の各項{bins === undefined ? '' : `（幅 2Δ のビンの数 K = ${bins.toFixed(0)}）`}</caption>
        <thead>
          <tr><th>線</th><th>発火の数 N</th><th>一致した数 N_coinc</th><th>偶然の一致 N_model N_orig / K</th><th>正規化 1 − N_orig / K</th><th>Γ</th></tr>
        </thead>
        <tbody>
          <tr><td>元のモデル</td><td class="font-mono">{r.points[k].lost ? '発散' : r.points[k].fired}</td><td></td><td></td><td></td><td></td></tr>
          {#each counted.filter(c => !hidden.includes(c.model)) as { model, row } (model)}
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
        <p>区画と、重ねるモデルと、詳しく見るモデルは、上の「元の発火を保つか」のカードで選ぶ。</p>
      {/snippet}
    </Card>
  </div>

  <Card kicker="データ" title="元のモデルの波形" subtitle={`${r.input.spec.target} を置き換えずに回した run。${r.input.points[k]}。${r.input.trained.length > 0 ? `この入力は ${r.input.trained.join('・')} の学習データ。` : ''}上から注入電流、区画ごとの膜電位、内部電流、ゲート、ゲートでない状態`}>
    {#snippet controls()}
      {#if r.points.length > 1}
        <label class="control"
          >{r.input.points[k]}
          <input type="range" min="0" max={r.points.length - 1} step="1" bind:value={point} /></label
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
      <div {@attach plot(size => lineChart(size, { traces: [currents[k]], xDomain: shown, xLabel: '時間 (ms)', yLabel: r.input.unit ? `I (${r.input.unit})` : 'I' }))}></div>
    </figure>
    {@const w = typeof detail === 'object' ? detail.whole : null}
    {#if comps.length === 0}
      <p class="note">出す区画を選ぶと出る。</p>
    {:else if !w}
      <p class="note">{typeof detail === 'string' ? `読めなかった：${detail}` : '波形を読んでいる。'}</p>
    {:else}
      <figure>
        <figcaption>膜電位 V <small>{r.input.points[k]}</small></figcaption>
        <div {@attach plot(size => lineChart(size, { traces: w.voltage, xDomain: shown, xLabel: '時間 (ms)', yLabel: '膜電位 (mV)' }))}></div>
      </figure>
      {#if w.internal.length > 0}
        <figure>
          <figcaption>内部電流 I_internal <small>隣の区画との結合電流。刺激した区画は注入電流も含む</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: w.internal, xDomain: shown, xLabel: '時間 (ms)', yLabel: 'I_internal (µA/cm²)' }))}></div>
        </figure>
      {/if}
      <figure>
        <figcaption>ゲート <small>開いている割合（0〜1）</small></figcaption>
        <div {@attach plot(size => lineChart(size, { traces: w.gates, xDomain: shown, xLabel: '時間 (ms)', yLabel: 'ゲート' }))}></div>
      </figure>
      {#each w.states as state (state.label)}
        <figure>
          <figcaption>{state.label} <small>ゲートでない状態（Traub の XI は Ca 濃度）</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: [state], xDomain: shown, xLabel: '時間 (ms)', yLabel: state.label }))}></div>
        </figure>
      {/each}
      {@const groups = view.models.find(m => m.name === pairModel)?.groups ?? []}
      {#if groups.length > 0}
        <GroupGates model={pairModel} {groups} gates={w.gates} domain={shown} />
      {/if}
    {/if}
    {#snippet info()}
      <p>置き換える前の元の式のまま回した run の、区画ごとの値をそのまま描く。上の「入力と応答」の元のモデルの線と同じ run。学習の系列（fit. で始まる入力）では、これが学習器の学習データそのもので、学習した区画の群のゲートの軌道と膜電位が学習に使われる。</p>
      <p>内部電流は隣の区画との結合電流（注入した区画では注入電流も含む）。1 区画のネットでは隣が無いので注入電流だけになる。掃引の点は上のカードと共有する。</p>
    {/snippet}
  </Card>

  {#if isSteadySweep(r.input)}
    {@const curves = rateCurves(r)}
    <Card kicker="定常電流" title="i-f カーブ" subtitle={`${r.comp}。掃引の点ごとの、刺激の窓（${r.input.stimulus[0]}–${r.input.stimulus[1]} ms）の平均の発火率。線は入力と応答で重ねているモデル`}>
      {@const top = Math.max(1, ...curves.flatMap(c => c.points.map(p => p.y))) * 1.1}
      <div {@attach plot(() => seriesLegend(curves.map(c => c.label)))}></div>
      <div {@attach plot(size => lineChart(size, { traces: curves.flatMap((c, i) => [{ ...c, color: SERIES[i % SERIES.length], dashed: i > 0 }, { ...c, color: SERIES[i % SERIES.length], dots: true }]), xDomain: [r.input.values[0], r.input.values[r.input.values.length - 1]], yDomain: [0, top], xLabel: r.input.unit ? `注入電流 (${r.input.unit})` : '注入電流', yLabel: '発火率 (Hz)', legend: false }))}></div>
      {#snippet info()}
        <p>定常電流の大きさを掃引した系列だけに出す。発火率は、刺激の窓の中の発火の数を窓の長さで割った平均で、立ち上がりの発火も数える。元のモデルが発散した点と、列が発散した点は落とす。Γ が発火の時刻まで合うかを見るのに対し、これは発火の頻度だけを見る（位相がずれても頻度が合えば重なる）。</p>
      {/snippet}
    </Card>
  {/if}

  {#if done.length > 0 && !pairModel}
    <p class="note">{focused ? `詳しく見るモデル ${focused} は、この入力ではまだ回し終えていない。` : ''}1 組は、上の「元の発火を保つか」で、この入力にマスのあるモデルを選ぶと出る。</p>
  {:else if done.length > 0}
    {@const pair = typeof detail === 'object' ? detail.pair : null}
    {@const lost = r.points[k]?.lost ?? false}
    {@const ready = pair && pair.model === pairModel && !lost ? pair : null}
    {@const scope = `${pairModel}、${r.comp}、${r.input.points[k]}`}
    {@const onTrain = pairEntry ? r.input.trained.includes(pairEntry.name) : false}
    <!-- 読んでいる間は直前の高さを残す。1 組が 1 行に縮むとページが短くなり、上で選んでいる最中に表示位置が動くため。 -->
    <div bind:clientHeight={pairHeight} style:min-height={ready || typeof detail === 'string' || lost ? undefined : `${pairHeight}px`}>
      {#if typeof detail === 'string'}
        <p class="note">1 組を読めなかった：{detail}</p>
      {:else if lost}
        <p class="note">この点（{r.input.points[k]}）では元のモデル自身が発散しているので、1 組は比べない。上のカードで別の点を選ぶ。</p>
      {:else if !ready}
        <p class="note">1 組を読んでいる。</p>
      {:else if ready.family === 'kam'}
        <KamPair pair={ready} {scope} domain={shown} comp={r.comp} targets={r.input.replaceTargets} />
      {:else}
        <LearnedPair pair={ready} {scope} domain={shown} comp={r.comp} targets={r.input.replaceTargets} train={pairEntry?.train ?? null} {onTrain} />
      {/if}
    </div>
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
