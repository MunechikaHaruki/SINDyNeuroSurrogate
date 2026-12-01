<!-- 静的な模式図を 1 枚置く部品。name は <種類>/<名前> で、./diagrams.sh が ./src/<種類>/ から書き出した ./out/<種類>/<名前>.svg を出す。 -->
<script lang="ts">
  /** 書き出した SVG の URL。out/ は Git の外なので、書き出す前は空。 */
  const SVGS = import.meta.glob<string>('./out/*/*.svg', { eager: true, query: '?url', import: 'default' });

  let { name }: { name: string } = $props();

  const url = $derived(SVGS[`./out/${name}.svg`]);
</script>

{#if url}
  <img src={url} alt={name} class="w-full rounded-md bg-white p-2" />
{:else}
  <p class="note">図 {name} が無い。local/viewer/lib/diagrams/diagrams.sh で書き出す。</p>
{/if}
