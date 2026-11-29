<!--
  YAML の report の部品の並びを描く。形は ./yaml-page.ts が縛る。文の欄は数式・太字・リンク・@ラベル を HTML にし、図は渡された figure に名前を渡して描かせる。
-->
<script lang="ts" module>
  import { marked } from 'marked';
  import { math, texText } from './tex.ts';

  /** ラベルの表示と飛び先。 */
  export type Names = Map<string, { text: string; href: string }>;

  /** 一行の文を HTML にする。数式と太字とリンクだけを許す。 */
  export function plain(text: string): string {
    return texText(text)
      .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2">$1</a>');
  }

  /** Markdown の欄を HTML にする。数式は marked に渡すと _ や \ が崩れるので、印に置き換えてから組み、後で戻す。 */
  function markdown(text: string): string {
    const maths: string[] = [];
    const masked = text.replace(/\$\$([^$]+)\$\$|\$([^$]+)\$/g, (_, display: string | undefined, inline: string | undefined) => {
      maths.push(math(display ?? inline!, display !== undefined));
      return `MATH${maths.length - 1}MATH`;
    });
    return marked.parse(masked, { async: false }).replace(/MATH(\d+)MATH/g, (_, i: string) => maths[Number(i)]!);
  }

  /** HTML の #飛び先 を頭 prefix の付いた飛び先にし、@ラベル を names の飛び先へのリンクにする。@h<数> は導出の仮定。 */
  function link(html: string, prefix: string, names: Names): string {
    return html
      .replace(/href="#([^"]*)"/g, (_, anchor: string) => `href="#${prefix}${anchor}"`)
      .replace(/@([a-z0-9][a-z0-9-]*)/g, (whole, name: string) => {
        if (/^h\d+$/.test(name)) return `<span class="proof-h">${name}</span>`;
        const target = names.get(name);
        return target === undefined ? whole : `<a class="ref" href="${target.href}">${plain(target.text)}</a>`;
      });
  }
</script>

<script lang="ts">
  import type { Snippet } from 'svelte';
  import Card from './Card.svelte';
  import type { Block } from './yaml-page.ts';

  let {
    blocks,
    figure,
    names,
    prefix,
  }: {
    blocks: Block[];
    /** 名前の図を描く。 */
    figure: Snippet<[string]>;
    names: Names;
    /** 部品の id と #飛び先 の頭。実験の id と /。 */
    prefix: string;
  } = $props();

  const inline = (text: string | undefined) => (text === undefined ? '' : link(plain(text), prefix, names));
  const long = (text: string) => link(markdown(text), prefix, names);
  const display = (tex: string | undefined) => (tex === undefined ? '' : math(tex, true));
</script>

{#each blocks as block, index (index)}
  {#if 'def' in block}
    <div class="proof def" id={prefix + block.def}>
      <span class="proof-head"
        ><span class="proof-kind">定義</span><span class="proof-name">{block.def}</span>{#if block.symbol}<span>{@html inline('$' + block.symbol + '$')}</span>{/if}{#if block.unit}<span class="def-unit">［{block.unit}］</span>{/if}</span
      >
      {@html display(block.eq)}
      {#if block.means}<div class="eq-means">{@html long(block.means)}</div>{/if}
    </div>
  {:else if 'calc' in block}
    <details class="proof" id={prefix + block.theorem}>
      <summary>
        <span class="proof-head"><span class="proof-kind">定理</span><span class="proof-name">{block.theorem}</span><span class="proof-toggle"></span></span>
        {@html display(block.show ?? block.calc.at(-1)!.eq)}
        {#if block.means}<div class="eq-means">{@html long(block.means)}</div>{/if}
      </summary>
      <div class="proof-body">
        {#if block.from}
          <div class="proof-from">
            {#each block.from as item, i (i)}<div><span class="proof-h">h{i + 1}</span>{@html inline(item)}</div>{/each}
          </div>
        {/if}
        {#each block.calc as step, i (i)}
          <div class="proof-step">
            {#if step.by}<p class="proof-by">{@html inline(step.by)}</p>{/if}
            {@html display(step.eq)}
          </div>
        {/each}
      </div>
    </details>
  {:else if 'figure' in block}
    {@const note = block.note}
    {@const caption = block.caption}
    {@const title = block.title ?? ''}
    {#snippet kickerHtml()}{@html inline(block.kicker ?? '図')}{/snippet}
    {#snippet titleHtml()}{@html inline(title)}{/snippet}
    {#snippet captionHtml()}{@html inline(caption)}{/snippet}
    <Card kicker={kickerHtml} title={titleHtml} label={title} subtitle={caption === undefined ? undefined : captionHtml}>
      {@render figure(block.figure)}
      {#snippet info()}{#if note}{@html long(note)}{/if}{/snippet}
    </Card>
  {:else if 'table' in block}
    <table>
      <thead
        ><tr
          >{#each block.table.head as cell, i (i)}<th>{@html inline(cell)}</th>{/each}</tr
        ></thead
      >
      <tbody>
        {#each block.table.rows as row, r (r)}
          <tr
            >{#each row as cell, i (i)}<td>{@html inline(cell)}</td>{/each}</tr
          >
        {/each}
      </tbody>
    </table>
  {:else if block.means}
    <div class="proof eq-card">
      {@html display(block.eq)}
      <div class="eq-means">{@html long(block.means)}</div>
    </div>
  {:else}
    {@html display(block.eq)}
  {/if}
{/each}

<style>
  /* 色は ./palette.ts と同じ値 */
  .def {
    padding: 0.5rem 1rem 0.25rem;
  }
  .def-unit {
    margin-left: auto;
  }
  .def :global(.katex-display) {
    margin-block: 0.25rem;
  }
  .eq-card {
    padding: 0.25rem 1rem 0.5rem;
  }
  .eq-card :global(.katex-display) {
    margin-block: 0.5rem;
  }
  .eq-means {
    border-top: 1px dashed #dce1d8;
    padding-top: 0.25rem;
    font-size: 0.875rem;
  }
  .eq-means > :global(*) {
    margin-block: 0.25rem;
  }
  .proof {
    margin-block: 1rem;
    border: 1px solid #dce1d8;
    border-radius: 0.5rem;
    background: rgb(255 255 255 / 0.7);
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.05);
  }
  .proof > summary {
    display: block;
    cursor: pointer;
    list-style: none;
    padding: 0.5rem 1rem 0.25rem;
    user-select: none;
  }
  .proof > summary::-webkit-details-marker {
    display: none;
  }
  .proof > summary :global(.katex-display) {
    margin-block: 0.25rem;
  }
  .proof-head {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.75rem;
    color: #68736d;
  }
  .proof-kind {
    font-weight: 600;
    letter-spacing: 0.1em;
    color: #2d7565;
  }
  .proof-name {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .proof-toggle {
    margin-left: auto;
  }
  .proof-toggle::after {
    content: '開く ▸';
  }
  .proof[open] .proof-toggle::after {
    content: '閉じる ▾';
  }
  .proof-body {
    border-top: 1px solid #dce1d8;
    padding: 0.5rem 1rem;
  }
  .proof-from > div {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    padding-block: 0.125rem;
  }
  .proof :global(.proof-h) {
    width: 1.5rem;
    flex-shrink: 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.75rem;
    color: #68736d;
  }
  .proof-step :global(.katex-display),
  .proof-step :global(.katex-display > .katex) {
    text-align: left !important;
  }
  .proof-step :global(.katex-display) {
    margin-block: 0.25rem;
  }
  .proof-by {
    margin-top: 0.5rem;
    margin-bottom: 0;
  }
</style>
