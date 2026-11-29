<!-- 実験群 1comp のページ。Traub で群分けと縮約の仕方を比べる実験 1 つを、run の置き場ごとのタブで見せる：
  inputs は入力を選び、その入力の部品（../tabs/inputs.svelte：全モデルの比べ → 選んだモデルの入力と応答 → 1 組 → run の一覧）。比べのカードで詳しく見るモデルを選ぶ。
  models はそのモデルの組み立てと演算の回数（../tabs/models.svelte）、parts はそのモデルの学習器の中身（../tabs/parts.svelte）で、学習器が 2 つ以上なら parts の中のタブで 1 つずつ開く。
  19comp は 19 区画に当てたときの比べ（中身はこれから決める）、gpu は GPU の実測（../tabs/bench.svelte）。タブはどの実験でも同じ 5 つで、実験を移っても開いているタブを保つ。 -->
<script lang="ts" module>
  /** 実験群 1comp の実験の id → 何を回して何を見るかの一文。実験のページの頭に出す。 */
  export const experiments: Record<string, string> = {
    'all-groupings-1comp': 'ゲート h, n, a, c の全部の群分けを KAM・PCA・AE で縮約し、定常電流の掃引で元のモデルの発火をどこまで再現するかを比べる。物差しは coincidence factor Γ（±Δ 以内で一致した発火の数を、偶然の一致を引いて正規化したもの。[Kistler et al. 1997](https://doi.org/10.1152/jn.1997.77.5.2390)）。',
    'fluctuating-input-1comp': 'h+n をまとめた KAM・PCA・AE が、定常電流の外の入力（Kistler 1997 の揺らぐ電流）でも元のモデルの発火を再現するかを、定常電流と同じ物差しで比べる。',
    'test-1comp': 'テスト用。形式やコードを変えたらまず回す。KAM・PCA・AE を短い学習データで 2 つの学習器を持つ h+n_a+c に縮約し、短い定常電流の 2 点で回す。',

    'transfer-to-19comp': 'h+n と a+c をまとめた縮約（単一区画で学習）を Traub の 19 区画に当て、soma だけを置き換えるときと、Na と DR を持つ 5 区画を置き換えるときで、元のモデルの発火をどこまで再現するかを見る。',
    'test-19comp': 'テスト用。形式やコードを変えたらまず回す。h+n の KAM・PCA・AE を短い学習データで学習し、19 区画の soma を置き換えて短い定常電流の 2 点で回す。',

    'gpu-memory': '単一区画と 19 区画の Traub を、元のモデル・h+n の KAM・h+n の PCA と SINDy のサロゲート（19 区画では soma だけ、または Na と DR を持つ 5 区画を置き換える）で、細胞を並べ、刻みごとに全細胞をそろえて GPU で回す。1 スレッドが 1 区画を持つ。刻みをまたいで持ち越す状態（V、潜在 z、縮約しなかったゲート）は VRAM に置いて毎刻み読み書きし、刻みの中だけで使う値（z から作り直すゲートなど）はキャッシュ（レジスタ）に置く。ncu で 1 刻みの VRAM の読み書きの量とレジスタの数、レジスタから溢れた分を測り、持ち越す状態の少なさが VRAM の量に現れるかをモデルごとに確かめる。',
    'test-gpu': 'テスト用。形式やコードを変えたらまず回す。h+n の KAM を短い学習データで学習し、単一区画の短い定常電流で元のモデルと並べて 1024 細胞を GPU で測る（ncu も）。',
  };

  /** タブ：入力（全モデルの比べから 1 組まで）、詳しく見るモデルの組み立て、その学習器、19 区画への当てはめ、GPU の実測。どの実験でも同じ並び。 */
  const TABS = ['inputs', 'models', 'parts', '19comp', 'gpu'] as const;
  /** 開いているタブ。実験を移る（ページを作り直す）ときも保つ。 */
  const opened = $state<{ tab: (typeof TABS)[number] }>({ tab: 'inputs' });
</script>

<script lang="ts">
  import type { Experiments, ExperimentView } from '../../../shared/api.ts';
  import Inputs from '../tabs/inputs.svelte';
  import Models from '../tabs/models.svelte';
  import Parts from '../tabs/parts.svelte';
  import Bench from '../tabs/bench.svelte';

  let { view, version, measures }: { view: ExperimentView; version: number; measures: Experiments['measures'] } = $props();

  /** 学習の系列（モデルが学習した入力）。選ぶ前は、学習の系列でない最初の入力を開く。 */
  const trains = $derived(new Set(view.models.map(m => m.train).filter((t): t is string => t !== null)));
  let chosen = $state<string | undefined>();
  const input = $derived(chosen !== undefined && view.inputs.includes(chosen) ? chosen : (view.inputs.find(i => !trains.has(i)) ?? view.inputs[0]));

  const tab = $derived(opened.tab);
  /** inputs のタブで選んだ、詳しく見るモデル。 */
  let focused = $state('');
  /** parts のタブの中で開いている学習器（モデルが学習器を 2 つ以上持つとき、学習器 1 つにタブ 1 つ）。そのモデルに無ければ最初の学習器。 */
  let partPicked = $state('');
</script>

{#if input}
  <div class="not-prose flex flex-wrap items-end gap-1 border-b border-line" role="tablist">
    {#each TABS as t (t)}
      {@const name = t === 'inputs' ? input : t === 'models' || t === 'parts' ? focused : t === 'gpu' && view.benches.length > 0 ? `${view.benches.length} 本` : ''}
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
  {#if tab === 'gpu'}
    {#if view.benches.length > 0}<Bench {view} {version} />{:else}<p class="note">この実験は GPU の実測を持たない。</p>{/if}
  {:else if tab === '19comp'}
    {#if view.inputs.some(i => i.startsWith('traub19'))}<p class="note">19 区画に当てたときの比べ。何をどう見せるかはこれから決める。</p>{:else}<p class="note">この実験は 19 区画の入力を持たない。</p>{/if}
  {:else if !focused && tab !== 'inputs'}
    <p class="note">inputs のタブの「元の発火を保つか」で、詳しく見るモデルを選ぶ。</p>
  {:else if tab === 'models'}
    {#key focused}<Models {view} model={focused} {version} />{/key}
  {:else if tab === 'parts'}
    {@const parts = view.models.find(m => m.name === focused)?.parts ?? []}
    {@const part = parts.includes(partPicked) ? partPicked : parts[0]}
    {#if parts.length > 1}
      <div class="not-prose flex flex-wrap gap-2" role="tablist">
        {#each parts as name (name)}
          <button type="button" role="tab" aria-selected={name === part} class={['rounded-md border px-3 py-1 font-mono text-sm', name === part ? 'border-green bg-green/10 text-green' : 'border-line hover:bg-line/40']} onclick={() => (partPicked = name)}>{name}</button>
        {/each}
      </div>
    {/if}
    {#if part}{#key part}<Parts {view} {part} />{/key}{/if}
  {/if}
{:else}
  <p class="note">この実験は入力を持たない。</p>
{/if}
