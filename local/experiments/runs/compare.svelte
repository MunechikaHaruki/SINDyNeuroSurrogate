<!-- 比べのカード（口 compare）。実験のページが設定の下、タブの上に置き、どのタブでも同じものを見せる。
  問い「置換系は元の発火を保つか」の全体のざっくりした値：どれかの系列で回し終えたモデル × 全部の系列の掃引の点の、Γ のヒートマップ（./compare/heatmap.svelte）。選んでいる系列には依らない。
  比べる区画、重ねるモデル、詳しく見るモデルはここで選び、実験のページを通して inputs と model のタブへ渡す（タブからは受け取らない）。 -->
<script lang="ts">
  import type { CompareModel, CompareReply } from '../../../shared/api/compare.ts';
  import type { ExperimentView, Experiments } from '../../../shared/api/experiments.ts';
  import Heatmap from './compare/heatmap.svelte';
  import { later } from '../../lib/app/selection.svelte.ts';
  import { ask } from '../../lib/app/api.ts';
  import Card from '../../lib/draw/Card.svelte';
  import { untrack } from 'svelte';

  let {
    view,
    input,
    version,
    measures,
    comp = $bindable(),
    overlayPicked = $bindable(),
    overlay = $bindable([]),
    focused = $bindable(''),
    onSeries,
  }: {
    view: ExperimentView;
    /** 選んでいる系列。ヒートマップで枠に囲むだけで、表の中身は変えない。 */
    input: string;
    version: number;
    measures: Experiments['measures'];
    /** 選んだ区画。undefined は系列ごとの既定（置き換えた区画のうち刺激する区画）。 */
    comp?: string;
    /** 重ねる列として選んだモデル。undefined は既定。実験のページが URL の # と読み書きする。 */
    overlayPicked?: string[];
    /** 重ねる列（宣言の順）。選んだもののうち、絞り込みで残ったものだけ。外へ渡す。 */
    overlay?: string[];
    /** 詳しく見るモデル。外へ渡す（inputs の 1 組と model のタブ）。 */
    focused?: string;
    /** 別の系列を選んだとき。実験のページが系列を選び直す。 */
    onSeries: (input: string) => void;
  } = $props();

  const viewId = $derived(view.id);
  /** 全部の系列の表。読み直す間は前の答えを残す。 */
  let reply = $state.raw<CompareReply | string>();
  $effect(() => {
    const request = { experiment: viewId, comp };
    void version;
    return later(
      () => ask('compare', request),
      value => (reply = value),
    );
  });

  /** 列の選び方。選んでいるのはモデルの集まり（undefined は既定で、一番小さい減らした数の最初の群分けを全部の仕方で）。
   * 群分けのチェックはその群分けのモデル（全部の仕方）、仕方のチェックはその仕方のモデル（全部の群分け）、減らした数のチェックはその行のモデルを、まとめて出し入れする。
   * どれも全部選んでいればチェック、一部なら途中の印。同じ群分けでも膜電位へ吸収すると減らした数が変わるので、群分けは数と群分けの対 <数>|<群分け> で持つ。 */
  const pairKey = (p: CompareModel) => `${p.reduced}|${p.grouping}`;

  /** 選べるもの（減らした数ごとの群分けの並び、仕方）と、選んでいるモデル。 */
  function choose(items: CompareModel[], picked: string[] | undefined) {
    const counts = [...new Set(items.map(p => p.reduced))].sort((x, y) => x - y);
    const rows = counts.map(n => ({ n, keys: [...new Set(items.filter(p => p.reduced === n).map(pairKey))] }));
    const methods = [...new Set(items.map(p => p.method))];
    const first = rows[0]?.keys[0];
    const models = picked ?? items.filter(p => pairKey(p) === first).map(p => p.model);
    /** 条件に合うモデルのうち、選んでいる数と全部の数。 */
    const state = (match: (p: CompareModel) => boolean) => {
      const all = items.filter(match).map(p => p.model);
      const on = all.filter(m => models.includes(m)).length;
      return { all, checked: all.length > 0 && on === all.length, indeterminate: on > 0 && on < all.length };
    };
    return { rows, methods, models, state };
  }
  type Choice = ReturnType<typeof choose>;

  /** どれかの系列で回し終えたモデル（宣言の順）。 */
  const models = $derived(typeof reply === 'object' ? reply.models : []);
  /** 出す減らした状態の数（undefined は全部）。ヒートマップの行と、重ねるモデルの選びどころを絞る。 */
  let reducedShown = $state<number[] | undefined>();
  /** Γ がこの値より低いマスを薄く描く。行は消さない。 */
  let fade = $state(0);
  /** 出す数のモデル。下で重ねる列と詳しく見る列は、ここからだけ選ぶ。 */
  const pickable = $derived(models.filter(c => reducedShown === undefined || reducedShown.includes(c.reduced)));

  /** 比べのヒートマップに出すモデル（undefined は出す数のモデルを全部）。重ねる線とは別で、ヒートマップの行だけを決める。 */
  let rowsPicked = $state<string[] | undefined>();
  const rows = $derived(pickable.filter(c => rowsPicked === undefined || rowsPicked.includes(c.model)));

  /** 膜電位に重ねる列（宣言の順）。出す数のモデルからだけ選ぶ。ヒートマップのマスを押して出し入れする。 */
  const overlayList = $derived.by(() => {
    const models = choose(pickable, overlayPicked).models;
    return pickable.map(c => c.model).filter(m => models.includes(m));
  });

  /** 並びに値をまとめて入れるか外す。 */
  const toggleAll = <T,>(list: T[], values: T[], on: boolean): T[] => [...list.filter(v => !values.includes(v)), ...(on ? values : [])];

  /** 1 組に選んだ列（モデルの名前）。入力と応答で重ねている列からだけ選ぶ。重ねる列に無ければ、学習器を持つ最初の列（無ければ最初の列）。 */
  let chosen = $state('');
  const pairModel = $derived.by(() => (overlayList.includes(chosen) ? chosen : (overlayList.find(m => (view.models.find(x => x.name === m)?.parts.length ?? 0) > 0) ?? overlayList[0] ?? '')));
  // 重ねる列と詳しく見るモデルを外へ渡す
  $effect(() => {
    const next = overlayList;
    if (untrack(() => overlay.join('\n')) !== next.join('\n')) overlay = next;
  });
  $effect(() => {
    focused = pairModel;
  });

  /** 比べのヒートマップで押したモデルを、重ねる列に足すか外す。足したときは詳しく見るモデルにもする。 */
  function pickModel(model: string): void {
    const models = choose(pickable, overlayPicked).models;
    const adding = !models.includes(model);
    overlayPicked = toggleAll(models, [model], adding);
    if (adding) chosen = model;
  }

</script>

{#snippet picker(choice: Choice, title: string, set: (models: string[]) => void)}
  {@const flip = (match: (p: CompareModel) => boolean, on: boolean) => set(toggleAll(choice.models, choice.state(match).all, on))}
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

<Card kicker="比べ" title="元の発火を保つか" subtitle={`${comp ?? '刺激する区画'}。回し終えたモデル × 与えた電流の、発火の時刻の一致 Γ（1 で完全一致、0 で偶然と同じ）。減らした状態の数で行を絞り、Γ が値より低いマスは薄く描く`}>
  {#snippet controls()}
    {#if typeof reply === 'object'}
      {@const counts = [...new Set(models.map(c => c.reduced))].sort((x, y) => x - y)}
      {@const shownCounts = reducedShown ?? counts}
      <div class="flex w-full flex-wrap items-end gap-x-6 gap-y-3">
        <label class="control"
          ><span>区画</span>
          <select value={comp ?? ''} onchange={e => (comp = e.currentTarget.value || undefined)}>
            <option value="">刺激する区画（系列ごとの既定）</option>
            {#each reply.comps as name (name)}<option value={name}>{name}</option>{/each}
          </select></label
        >
        <fieldset class="control">
          <legend>減らした状態の数</legend>
          <div>
            {#each counts as n (n)}
              <label><input type="checkbox" checked={shownCounts.includes(n)} onchange={e => (reducedShown = toggleAll(shownCounts, [n], e.currentTarget.checked))} />{n}</label>
            {/each}
          </div>
        </fieldset>
        <label class="control"
          ><span>Γ がこれより低いマスを薄く <output class="whitespace-nowrap">{fade <= -1 ? '薄くしない' : fade.toFixed(2)}</output></span>
          <input type="range" min="-1" max="1" step="0.05" bind:value={fade} /></label
        >
      </div>
    {/if}
    {#if pickable.length > 0}
      <div class="flex w-full flex-wrap items-start gap-x-6 gap-y-3">{@render picker(choose(pickable, rowsPicked ?? pickable.map(c => c.model)), 'ヒートマップに出すモデル', models => (rowsPicked = models))}</div>
      <label class="control w-full"
        ><span>下で詳しく見るモデル（1 組・model）</span>
        <select value={pairModel} onchange={e => (chosen = e.currentTarget.value)}>
          {#each overlayList as model (model)}<option value={model}>{model}</option>{/each}
        </select></label
      >
    {/if}
  {/snippet}
  {#if typeof reply === 'string'}
    <p class="note">読めなかった：{reply}</p>
  {:else if !reply}
    <p class="note">読み込み中</p>
  {:else if models.length === 0}
    <p class="note">回し終えたモデルがまだ無い。</p>
  {:else}
    <Heatmap
      {view}
      {reply}
      {measures}
      {rows}
      {input}
      overlay={overlayList}
      focused={pairModel}
      faint={fade}
      {onSeries}
      onPick={(name, model) => {
        if (name === input) return pickModel(model);
        if (!overlayList.includes(model)) overlayPicked = [...overlayList, model];
        chosen = model;
        onSeries(name);
      }}
      />
  {/if}
  {#snippet info()}
    <p>物差しは、発火が一致したとみなす幅 Δ = ±{measures.coincidenceWindow} ms と、発火の時刻まで合うとみなす線 Γ ≥ {measures.gammaLine}。</p>
    <p>区画とモデルはこのカードで選び、下のタブはみなそれに従う。既定の区画は系列ごとに、置き換えた区画のうち刺激する区画（無ければ最初に置き換える区画）。選んだ区画を持たない系列のマスは空く。</p>
    <p>行はどれかの系列で回し終えたモデルで、その系列をまだ回し終えていないマスは空く。列が実験の全部の系列と掃引の点（目盛りは掃引の値、その下に系列の見出し、系列の境目に縦線。選んでいる系列は枠で囲む）で、マスの色と数字が Γ。Γ の上限は 1 で、色は −1〜1 に固定し（青が 1、白が 0 で偶然と同じ、赤が負）、Γ の目安以上の数字を太字にする。決まらないマスは灰色の「—」。モデルの名前かマスを押すと、そのモデルを下で重ねるモデルに足す（選んでいれば外す）。別の系列のマスを押すと、その系列に移ってそのモデルを重ねる。足したときは下で詳しく見るモデルにもする。名前の頭の ● は重ねているモデル、◉ は詳しく見ているモデル。</p>
    <p>減らした状態の数のチェックは、その数のモデルだけを行に出す（群ごとのゲートの数から潜在の本数を引いて足し、膜電位へ吸収したゲートの数を加えたもの）。「ヒートマップに出すモデル」のチェックは、ヒートマップの行だけを出し入れする（下で重ねる線は変えない）。下で重ねる線はマスを押して選ぶ。Γ のスライダーは行を消さず、値より低いマスを薄く描くだけ（左端は薄くしない）。</p>
  {/snippet}
</Card>
