<!--
  svx の report（../../reports/[<まとまり>/]<名前>.svx）に図を置く枠。札・題・一行の読みは文字列で渡し、$…$ の中だけを数式に組む。本体は図の部品を子に置く。

    <Figure kicker="補足の図" title="定常値曲線を逆に読む" caption="…">
      <Figures name="steady" />
    </Figure>
-->
<script lang="ts">
  import type { Snippet } from 'svelte';
  import Card from './Card.svelte';
  import { texText } from './tex.ts';

  let { kicker = '図', title = '', caption, children }: { kicker?: string; title?: string; caption?: string; children: Snippet } = $props();
</script>

{#snippet kickerHtml()}{@html texText(kicker)}{/snippet}
{#snippet titleHtml()}{@html texText(title)}{/snippet}
{#snippet captionHtml()}{@html texText(caption ?? '')}{/snippet}
<Card kicker={kickerHtml} title={titleHtml} label={title} subtitle={caption === undefined ? undefined : captionHtml}>
  {@render children()}
</Card>
