<!--
  図のカード。上に何の図か（kicker）と題、その下に一行の読み（subtitle）、操作欄（controls）、本体を置く。
  札・題・一行の読みは文字列のほか、数式やリンクを組んだ snippet でも渡せる。題を snippet で渡すときは、読み上げの名前を label に渡す。
  見たいときにだけ開くものは畳む。本体（children）は省ける。more は moreLabel の見出しで畳む追加の図や表、info は「説明」で畳む文章と式。

    <Card kicker="時間" title="縮約の比較" subtitle="発火 17 回／17 回" moreLabel="Ca と AHP も比べる">
      {#snippet controls()}<label class="control">…</label><button onclick={reset}>初期状態</button>{/snippet}
      <div {@attach plot(size => lineChart(size, { … }))}></div>
      <figure><figcaption>3乗の寄与 <small>歪度 0.3</small></figcaption><div {@attach plot(…)}></div></figure>
      {#snippet more()}<div {@attach plot(…)}></div>{/snippet}
      {#snippet info()}<p>…</p>{/snippet}
    </Card>

  本体の小さな図は素の figure で書き、figcaption を見出し、その中の small を右に添える一言にする（組版は下の style の .card-body）。
  actions は題の右に置く素のボタンで、操作欄の入力より抽象度の高い、Card ごと外へ持ち出す操作（図を保存する）に使う。状態を戻すボタンは操作欄に置く。
  figure の中に figure を並べると、小さな図を 2 列にする（狭い画面では 1 列）。
-->
<script lang="ts">
  import type { Snippet } from 'svelte';

  let {
    kicker,
    title,
    label,
    subtitle,
    actions,
    controls,
    more,
    moreLabel = 'ほかの図',
    info,
    children,
  }: {
    kicker?: string | Snippet;
    title: string | Snippet;
    label?: string;
    subtitle?: string | Snippet;
    actions?: Snippet;
    controls?: Snippet;
    more?: Snippet;
    moreLabel?: string;
    info?: Snippet;
    children?: Snippet;
  } = $props();
</script>

{#snippet fold(summary: string, content: Snippet)}
  <details class="card-fold">
    <summary>{summary}</summary>
    <div class="card-body prose prose-sm prose-stone prose-code:before:content-none prose-code:after:content-none">{@render content()}</div>
  </details>
{/snippet}

<!-- 見た目は下の <style> の .card。見出しと操作欄は、置いた画面の本文の組版（prose）を受けないようにする。 -->
<section class="card" aria-label={typeof title === 'string' ? title : label}>
  <header class="not-prose">
  <div>
    <h2>
      {#if typeof kicker === 'string'}<span>{kicker}</span>{:else if kicker}<span>{@render kicker()}</span>{/if}{#if typeof title === 'string'}{title}{:else}{@render title()}{/if}
    </h2>
    {#if typeof subtitle === 'string'}<p>{subtitle}</p>{:else if subtitle}<p>{@render subtitle()}</p>{/if}
  </div>
  {#if actions}
    <div class="card-actions">{@render actions()}</div>
  {/if}
  </header>
  {#if controls}
  <div class="card-controls not-prose">{@render controls()}</div>
  {/if}
  <div class="card-body prose prose-sm prose-stone prose-code:before:content-none prose-code:after:content-none">{@render children?.()}</div>
  {#if more}{@render fold(moreLabel, more)}{/if}
  {#if info}{@render fold('説明', info)}{/if}
</section>

<style>
  /* 層に入れず、置いた画面の prose より強くする。色は ./palette.ts と同じ値 */
  /* 図のカード。題と一行の読み、操作欄、本体、畳む部分 */
  .card {
    min-width: 0;
    border: 1px solid #dce1d8;
    border-radius: 0.75rem;
    background: rgb(255 255 255 / 0.8);
    padding: 1rem;
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.05);
  }
  @media (max-width: 640px) {
    .card {
      padding-inline: 0.75rem;
    }
  }
  .card > header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
  }
  .card > header > div:first-child {
    min-width: 0;
  }
  .card > header h2 {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    margin: 0;
    font-size: 0.875rem;
    line-height: 1.25rem;
    font-weight: 600;
    color: #273530;
  }
  /* 何の図か（kicker） */
  .card > header h2 > span {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    color: #2d7565;
  }
  .card > header p {
    margin: 0.125rem 0 0;
    font-size: 0.75rem;
    line-height: 1.5rem;
    color: #68736d;
  }
  .card-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: 1rem 1.5rem;
    margin-bottom: 0.75rem;
    border-radius: 0.5rem;
    background: #f8f7f2;
    padding: 1rem;
  }
  .card-fold {
    margin-top: 0.5rem;
    font-size: 0.75rem;
    color: #68736d;
  }
  .card-fold > summary {
    cursor: pointer;
    user-select: none;
    transition: color 150ms;
  }
  .card-fold > summary:hover {
    color: #273530;
  }
  .card-fold > .card-body {
    margin-top: 0.25rem;
    font-size: 0.75rem;
    line-height: 1.5rem;
  }
  /* Card の題の右に置く、Card ごと外へ持ち出す操作のボタン（actions。図の保存など） */
  .card-actions {
    display: flex;
    flex-shrink: 0;
    gap: 0.25rem;
  }
  .card-actions > :global(button) {
    align-self: flex-start;
    padding: 0.125rem 0.5rem;
    font-size: 0.75rem;
    color: #68736d;
  }
  /* Card の本体と畳んだ部分の組版（文の組版は置いた画面の prose）。小さな図は素の figure、figcaption が見出し、その中の small が右に添える一言。figure の中に figure を並べると 2 列 */
  .card-body {
    max-width: none;
  }
  .card-body :global(figure) {
    min-width: 0;
    margin-block: 1rem;
  }
  .card-body :global(figcaption) {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    margin: 0 0 0.25rem;
    font-size: 0.875rem;
    font-weight: 600;
    color: #273530;
  }
  .card-body :global(figcaption small) {
    font-weight: 400;
    color: #68736d;
    font-variant-numeric: tabular-nums;
  }
  .card-body :global(figure:has(> figure)) {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.5rem;
    border-top: 1px solid #dce1d8;
    padding-top: 1.25rem;
  }
  @media (max-width: 640px) {
    .card-body :global(figure:has(> figure)) {
      grid-template-columns: minmax(0, 1fr);
    }
  }
  .card-body :global(figure > figure) {
    margin-block: 0;
  }
</style>
