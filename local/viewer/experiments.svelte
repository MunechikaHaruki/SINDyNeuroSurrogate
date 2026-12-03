<!-- 左の experiments を開いたページ。宣言（config/experiments.yaml）の実験 1 つをそのまま見せる：説明と設定（宣言の欄を YAML のまま。回し直しの目安は左の目次の名前の右）、その下に run の置き場ごとのタブ。
  inputs は入力を選び、その入力の比べ（./inputs.svelte：全モデルの比べ → 選んだモデルの入力と応答 → 1 組 → run の一覧）。比べのカードで詳しく見るモデルを選ぶ。
  model はそのモデルの組み立てと演算の回数と、その下に学習器の切り替えと学習器の中身（./runs/model.svelte。学習データのカードから学習した入力の inputs へ移れる）。学習器が 1 つでも切り替えを出す。
  bench は実験の GPU の実測の一覧（./runs/bench.svelte。今はツールの出力へのリンクだけ）。どの実験でもタブは同じ 3 つを出し、中身の無いタブはそう言う。部品は画面の口ごと（runs/<口>.svelte）で、タブはそれを並べる。実験を移っても開いているタブを保つ。 -->
<script lang="ts" module>
  import type { ExperimentView, Experiments } from '../../shared/api/experiments.ts';
  import { marked } from 'marked';
  import Section from './lib/draw/section.svelte';

  /** 実験のページが受け取るもの。実験（計算する機械が組んだ設定と組の状態。読み直すたびに入れ替わる）、run の数（増えたら読み直す）、比べ方の物差し。 */
  export type ExperimentProps = {
    view: ExperimentView;
    version: number;
    measures: Experiments['measures'];
  };

  /** タブ：入力（全モデルの比べから 1 組まで）、詳しく見るモデル（組み立てと、その学習器）、GPU の実測。どの実験でも全部出す。 */
  const TABS = ['inputs', 'model', 'bench'] as const;
  /** 開いているタブ。実験を移る（ページを作り直す）ときも保つ。 */
  const opened = $state<{ tab: (typeof TABS)[number] }>({ tab: 'inputs' });
</script>

<script lang="ts">
  import Inputs from './runs/inputs.svelte';
  import Model from './runs/model.svelte';
  import Bench from './runs/bench.svelte';
  import { seriesTable } from './lib/app/series.ts';
  import { hash as readHash, replaceHash } from './lib/app/hash.svelte.ts';
  import { untrack } from 'svelte';

  let { view, version, measures }: ExperimentProps = $props();

  /** 学習の系列（モデルが学習した入力）。選ぶ前は、学習の系列でない最初の入力を開く。 */
  const trains = $derived(new Set(view.models.map(m => m.train).filter((t): t is string => t !== null)));
  let chosen = $state<string | undefined>();
  const input = $derived(chosen !== undefined && view.inputs.includes(chosen) ? chosen : (view.inputs.find(i => !trains.has(i)) ?? view.inputs[0]));

  /** 入力の選び方の表（入力どうしで違う欄だけを列にする）。 */
  const table = $derived(seriesTable(view.inputs, trains));

  /** 開いているタブ。 */
  const tab = $derived(opened.tab);
  /** inputs のタブで選んだ、詳しく見るモデル。 */
  let focused = $state('');
  /** inputs のタブで重ねるモデル。undefined は既定。 */
  let overlayPicked = $state<string[] | undefined>();

  // URL の # （`<実験>/<系列>/<重ねるモデル>`）から系列と重ねるモデルを読む。この実験を指していなければ読まない。
  $effect.pre(() => {
    const [id, series, models] = readHash().split('/');
    if (id !== view.id) return;
    untrack(() => {
      if (series && series !== chosen) chosen = series;
      const list = models ? models.split(',') : undefined;
      if (list && list.join(',') !== (overlayPicked ?? []).join(',')) overlayPicked = list;
    });
  });
  // 選んだ系列と重ねるモデルを URL の # に書く（重ねるモデルを選んでいなければ書かない）。
  $effect(() => {
    const parts = [view.id, input, ...(overlayPicked ? [overlayPicked.join(',')] : [])];
    untrack(() => replaceHash(parts.join('/')));
  });
</script>

<header>
  <h2 class="!mt-0 font-mono">{view.id}</h2>
  <p>{@html marked.parseInline(view.description)}</p>
</header>
<Section id="setup" label="設定">
  <pre class="overflow-x-auto text-sm"><code>{view.declared}</code></pre>
</Section>
{#if input}
  <div class="not-prose flex flex-wrap items-end gap-1 border-b border-line" role="tablist">
    {#each TABS as t (t)}
      {@const name = t === 'inputs' ? (table.rows.find(r => r.name === input)?.cells.join(' · ') ?? input) : t === 'model' ? focused : t === 'bench' ? (view.benches.length > 0 ? `${view.benches.length} 本` : '') : ''}
      <button type="button" role="tab" aria-selected={tab === t} class={['-mb-px rounded-t-md border px-4 py-2 text-left', tab === t ? 'border-line border-b-paper bg-paper' : 'border-transparent text-muted-foreground hover:text-ink']} onclick={() => (opened.tab = t)}><span class="block font-mono text-xs font-semibold text-green">{t}</span><span class="block font-mono text-sm">{name || '—'}</span></button>
    {/each}
  </div>
  <!-- inputs は選んだ状態を保つため、ほかのタブを開いている間も消さずに隠す -->
  <div class={['flex flex-col gap-6', tab !== 'inputs' && 'hidden']}>
    <table class="not-prose text-sm">
      <thead>
        <tr><th class="pr-4 text-left font-normal text-muted-foreground">入力</th>{#each table.heads as head (head)}<th class="pr-4 text-left font-normal text-muted-foreground">{head}</th>{/each}</tr>
      </thead>
      <tbody>
        {#each table.rows as row (row.name)}
          <tr class={['cursor-pointer', row.name === input ? 'bg-green/10 text-green' : 'hover:bg-line/40']} title={row.name} onclick={() => (chosen = row.name)}>
            <td class="pr-4"><button type="button" class="font-mono" aria-pressed={row.name === input} onclick={() => (chosen = row.name)}>{row.name === input ? '●' : '○'}</button>{#if row.train}<small class="ml-1 text-muted-foreground">学習</small>{/if}</td>
            {#each row.cells as cell, i (i)}<td class="py-1 pr-4 font-mono">{cell}</td>{/each}
          </tr>
        {/each}
      </tbody>
    </table>
    {#key input}
      <Inputs {view} {input} {version} {measures} bind:focused bind:overlayPicked onSeries={name => (chosen = name)} />
    {/key}
  </div>
  {#if tab === 'bench'}
    {#if view.benches.length > 0}<Bench experiment={view.id} {version} />{:else}<p class="note">この実験は GPU の実測を持たない。</p>{/if}
  {:else if !focused && tab !== 'inputs'}
    <p class="note">inputs のタブの「元の発火を保つか」で、詳しく見るモデルを選ぶ。</p>
  {:else if tab === 'model'}
    <div class="flex flex-col gap-6">
      {#key focused}<Model
          {view}
          model={focused}
          {version}
          onInput={name => {
            chosen = name;
            opened.tab = 'inputs';
          }}
        />{/key}
    </div>
  {/if}
{:else}
  <p class="note">この実験は入力を持たない。</p>
{/if}
