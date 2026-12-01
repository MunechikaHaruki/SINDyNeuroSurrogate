<!-- 左の experiments を開いたページ。宣言（config/experiments.yaml）の実験 1 つをそのまま見せる：説明と設定（束ねた元のモデル・群分け・仕方・系列の名前と、回し直しの目安）、その下に run の置き場ごとのタブ。
  inputs は入力を選び、その入力の比べ（./inputs.svelte：全モデルの比べ → 選んだモデルの入力と応答 → 1 組 → run の一覧）。比べのカードで詳しく見るモデルを選ぶ。
  model はそのモデルの組み立てと演算の回数（./runs/models.svelte）と、その下に学習器の切り替えと学習器の中身（./runs/parts.svelte。学習データのカードから学習した入力の inputs へ移れる）。学習器が 1 つでも切り替えを出す。
  bench は GPU の実測（./bench.svelte）。どの実験でもタブは同じ 3 つを出し、中身の無いタブはそう言う。部品は run の置き場ごと（runs/）で、タブはそれを並べる。実験を移っても開いているタブを保つ。 -->
<script lang="ts" module>
  import type { Experiments, ExperimentView } from '../../shared/api.ts';
  import { marked } from 'marked';
  import Section from './lib/section.svelte';

  /** 実験のページが受け取るもの。実験（計算する機械が組んだ設定と組の状態。読み直すたびに入れ替わる）、run の数（増えたら読み直す）、比べ方の物差し。 */
  export type ExperimentProps = {
    view: ExperimentView;
    version: number;
    measures: Experiments['measures'];
  };

  /** 回し直しの目安の一文。まだ何も回していなければそう言う。 */
  function rerunText({ seconds, done, total }: ExperimentView['rerun']): string {
    if (done === 0) return `まだ回していない（run ${total} 本）`;
    const time = seconds < 90 ? `${Math.round(seconds)} 秒` : `${Math.round(seconds / 60)} 分`;
    return `約 ${time}（run ${done} / ${total} 本）`;
  }

  /** 設定に出す行。宣言の中身はタブが持つので名前だけ。比べ方（物差しと GPU の実測）はタブの答えが持つので出さない。 */
  const SETUP_ROWS = ['元のモデル', '群分け', '仕方', '系列'];
  /** タブ：入力（全モデルの比べから 1 組まで）、詳しく見るモデル（組み立てと、その学習器）、GPU の実測。どの実験でも全部出す。 */
  const TABS = ['inputs', 'model', 'bench'] as const;
  /** 開いているタブ。実験を移る（ページを作り直す）ときも保つ。 */
  const opened = $state<{ tab: (typeof TABS)[number] }>({ tab: 'inputs' });
</script>

<script lang="ts">
  import Inputs from './runs/inputs.svelte';
  import Models from './runs/models.svelte';
  import Parts from './runs/parts.svelte';
  import Bench from './runs/bench.svelte';

  let { view, version, measures }: ExperimentProps = $props();

  /** 学習の系列（モデルが学習した入力）。選ぶ前は、学習の系列でない最初の入力を開く。 */
  const trains = $derived(new Set(view.models.map(m => m.train).filter((t): t is string => t !== null)));
  let chosen = $state<string | undefined>();
  const input = $derived(chosen !== undefined && view.inputs.includes(chosen) ? chosen : (view.inputs.find(i => !trains.has(i)) ?? view.inputs[0]));

  /** 開いているタブ。 */
  const tab = $derived(opened.tab);
  /** inputs のタブで選んだ、詳しく見るモデル。 */
  let focused = $state('');
  /** model のタブの中で開いている学習器（学習器 1 つにボタン 1 つ）。そのモデルに無ければ最初の学習器。 */
  let partPicked = $state('');
</script>

<header>
  <h2 class="!mt-0 font-mono">{view.id}</h2>
  <p>{@html marked.parseInline(view.description)}</p>
</header>
<Section id="setup" label="設定">
  <table>
    <tbody>
      {#each view.setup.filter(row => SETUP_ROWS.includes(row.label)) as row (row.label)}
        <tr>
          <th scope="row" class="pr-4 !text-left align-top whitespace-nowrap">{row.label}</th>
          <td
            >{#each row.items as item, i (item.name)}{#if i > 0}・{/if}{#if view.inputs.includes(item.name)}<span class="font-mono"><code>{item.name}</code></span>{:else}<code>{item.name}</code>{/if}{/each}</td
          >
        </tr>
      {/each}
      <tr>
        <th scope="row" class="pr-4 !text-left align-top whitespace-nowrap">回し直し</th>
        <td><small class="text-muted-foreground">{rerunText(view.rerun)}</small></td>
      </tr>
    </tbody>
  </table>
</Section>
{#if input}
  <div class="not-prose flex flex-wrap items-end gap-1 border-b border-line" role="tablist">
    {#each TABS as t (t)}
      {@const name = t === 'inputs' ? input : t === 'model' ? focused : t === 'bench' ? (view.benches.length > 0 ? `${view.benches.length} 本` : '') : ''}
      <button type="button" role="tab" aria-selected={tab === t} class={['-mb-px rounded-t-md border px-4 py-2 text-left', tab === t ? 'border-line border-b-paper bg-paper' : 'border-transparent text-muted-foreground hover:text-ink']} onclick={() => (opened.tab = t)}><span class="block font-mono text-xs font-semibold text-green">{t}</span><span class="block font-mono text-sm">{name || '—'}</span></button>
    {/each}
  </div>
  <!-- inputs は選んだ状態を保つため、ほかのタブを開いている間も消さずに隠す -->
  <div class={['flex flex-col gap-6', tab !== 'inputs' && 'hidden']}>
    <div class="not-prose flex flex-wrap items-center gap-2">
      <span class="text-sm text-muted-foreground">入力</span>
      {#each view.inputs as name (name)}
        <button type="button" class={['rounded-md border px-3 py-1 font-mono text-sm', name === input ? 'border-green bg-green/10 text-green' : 'border-line hover:bg-line/40']} onclick={() => (chosen = name)}
          >{name}{#if trains.has(name)}<small class="ml-1 text-muted-foreground">学習</small>{/if}</button
        >
      {/each}
    </div>
    {#key input}
      <Inputs {view} {input} {version} {measures} bind:focused />
    {/key}
  </div>
  {#if tab === 'bench'}
    {#if view.benches.length > 0}<Bench {view} {version} />{:else}<p class="note">この実験は GPU の実測を持たない。</p>{/if}
  {:else if !focused && tab !== 'inputs'}
    <p class="note">inputs のタブの「元の発火を保つか」で、詳しく見るモデルを選ぶ。</p>
  {:else if tab === 'model'}
    {@const parts = view.models.find(m => m.name === focused)?.parts ?? []}
    {@const part = parts.includes(partPicked) ? partPicked : parts[0]}
    <div class="flex flex-col gap-6">
      {#key focused}<Models {view} model={focused} {version} />{/key}
      {#if parts.length > 0}
        <div class="not-prose flex flex-wrap items-center gap-2" role="tablist">
          <span class="text-sm text-muted-foreground">学習器</span>
          {#each parts as name (name)}
            <button type="button" role="tab" aria-selected={name === part} class={['rounded-md border px-3 py-1 font-mono text-sm', name === part ? 'border-green bg-green/10 text-green' : 'border-line hover:bg-line/40']} onclick={() => (partPicked = name)}>{name}</button>
          {/each}
        </div>
      {/if}
      {#if part}{#key part}<Parts
            {view}
            {part}
            onInput={name => {
              chosen = name;
              opened.tab = 'inputs';
            }}
          />{/key}{/if}
    </div>
  {/if}
{:else}
  <p class="note">この実験は入力を持たない。</p>
{/if}
