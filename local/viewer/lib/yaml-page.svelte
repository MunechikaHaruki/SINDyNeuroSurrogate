<!-- YAML の report のページの本体。宣言（形は ./yaml-page.ts）を節の題ごとに節（./section.svelte）にして書いた順に並べ、部品は ./yaml-blocks.svelte が描く。
  図は渡された figure に図の名前を渡して描かせる。#<id>/<飛び先>（ラベル、節の題）に変わったら、その飛び先へ移る。 -->
<script lang="ts">
  import { tick, type Snippet } from 'svelte';
  import { hash } from './hash.svelte.ts';
  import Section from './section.svelte';
  import Blocks, { type Names } from './yaml-blocks.svelte';
  import { anchorOf, labelsOf, parsePage } from './yaml-page.ts';

  let {
    source,
    id,
    figure,
  }: {
    /** 宣言の YAML。 */
    source: string;
    /** 飛び先の頭。実験の id か theory。 */
    id: string;
    /** 名前の図を描く。 */
    figure: Snippet<[string]>;
  } = $props();

  /** 原典の飛び先。DOI は doi.org、URL はそのまま。 */
  const sourceHref = (s: string) => (s.startsWith('10.') ? `https://doi.org/${s}` : /^https?:\/\//.test(s) ? s : undefined);

  const read = $derived.by(() => {
    try {
      return { page: parsePage(source), error: '' };
    } catch (e) {
      return { page: undefined, error: (e as Error).message };
    }
  });
  const prefix = $derived(`${id}/`);
  const names = $derived<Names>(new Map(read.page ? labelsOf(read.page).map(({ name, text }) => [name, { text, href: `#${prefix}${name}` }]) : []));

  // #<id>/<飛び先> に変わったら、その飛び先へ移る
  $effect(() => {
    const target = hash();
    if (!target.startsWith(prefix)) return;
    void tick().then(() => document.getElementById(target)?.scrollIntoView());
  });
</script>

{#if !read.page}
  <div class="panel caution"><p>{id} の宣言が型に合わない：{read.error}</p></div>
{:else}
  {#each read.page.sections as [title, blocks] (title)}
    <Section id={anchorOf(title)} label={title}>
      <div id={prefix + anchorOf(title)} class="prose-column w-full min-w-0">
        <Blocks {blocks} {figure} {names} {prefix} />
      </div>
    </Section>
  {/each}
  {#if read.page.sources.length > 0}
    <Section id="sources" label="原典">
      <ul>
        {#each read.page.sources as s (s)}
          {@const href = sourceHref(s)}
          <li>
            {#if href}<a {href}>{s}</a>{:else}{s}{/if}
          </li>
        {/each}
      </ul>
    </Section>
  {/if}
{/if}
