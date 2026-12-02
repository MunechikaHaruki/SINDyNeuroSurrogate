<!-- 学習器 1 本（runs/parts/<学習器>/）の部品。実験のページが model のタブで、モデルの組み立ての下に置く。縮約の系統によらない共通の層で、
  学習器の答えを頼み、学習器のカード（cell type・形・群のゲート・潜在、学習した入力と使うモデル）を置いて、その下を系統ごとの部品に任せる：学習した縮約（PCA・AE と SINDy・UDE）は ./parts/learned.svelte、KAM は ./parts/kam.svelte。ここは系統の中身を知らない。 -->
<script lang="ts">
  import type { ExperimentView, PartsReply, Window } from '../../../shared/api.ts';
  import { ask } from '../lib/app/api.ts';
  import { later, SETTLE } from '../lib/app/selection.svelte.ts';
  import Card from '../lib/draw/Card.svelte';
  import Kam from './parts/kam.svelte';
  import Learned from './parts/learned.svelte';

  let { view, part, onInput }: { view: ExperimentView; part: string; /** 学習した入力のページを開く。 */ onInput?: (input: string) => void } = $props();

  /** 設定の行のうち、系統ごとの部品が出すもの。 */
  const SPLIT = new Set(['圧縮器', '右辺']);

  /** この学習器を使うモデル（宣言の順）。 */
  const users = $derived(view.models.filter(m => m.parts.includes(part)).map(m => m.name));

  /** 頼み方の、学習データの図に描く区画と時間の範囲。学習データを持つ系統の部品が選ぶ（省けば計算する機械の既定）。 */
  let comps = $state<string[] | undefined>();
  let range = $state<Window | undefined>();

  let reply = $state.raw<PartsReply | string>();
  $effect(() => {
    const request = { experiment: view.id, part, comps, window: range };
    return later(
      () => ask('parts', request),
      value => (reply = value),
      SETTLE,
    );
  });
</script>

{#snippet row(label: string, value: string)}
  <tr><th scope="row" class="pr-4 !text-left font-normal whitespace-nowrap">{label}</th><td class="font-mono">{value}</td></tr>
{/snippet}

{#if typeof reply === 'string'}
  <p class="note" aria-live="polite">停止：{reply}</p>
{:else if !reply}
  <p class="note">学習器を読んでいる。</p>
{:else}
  {@const r = reply}
  <Card kicker="学習器" title={r.label} subtitle={r.run}>
    <table>
      <tbody>
        {#each r.setup.filter(s => !SPLIT.has(s.label)) as s (s.label)}{@render row(s.label, s.value)}{/each}
        {#if r.train}<tr><th scope="row" class="pr-4 !text-left font-normal whitespace-nowrap">学習した入力</th><td><span class="font-mono">{r.train}</span></td></tr>{/if}
        <tr
          ><th scope="row" class="pr-4 !text-left font-normal whitespace-nowrap">使うモデル</th><td
            >{#each users as name, i (name)}{#if i > 0}・{/if}<span class="font-mono">{name}</span>{/each}</td
          ></tr
        >
      </tbody>
    </table>
    {#snippet info()}
      <p>この学習器は {r.label} の状態だけを潜在 {r.latents.join('・')} へまとめ、ほかの学習器の潜在とは混ぜない。同じ群を持つモデルどうしは、この学習器を共有する。</p>
    {/snippet}
  </Card>

  {#if r.compressor.kind === 'kam'}
    <Kam {r} />
  {:else}
    <Learned {r} {onInput} bind:comps bind:range />
  {/if}
{/if}
