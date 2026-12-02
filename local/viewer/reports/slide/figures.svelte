<!--
  研究報告のスライド（../slide.svx）の図。name で図を選ぶ。
  他人の図（論文・教科書・NeuroMorpho）は公開しないので ref/ に手元の原本への link だけを置き、Git には入れない（.gitignore）。
  ref/ に無い図は、何の図かの文字だけを出す。
-->
<script lang="ts">
  /** ref/ の図のファイル名 → URL（無いファイルは載らない）。 */
  const files = import.meta.glob('./ref/*.png', { eager: true, query: '?url', import: 'default' }) as Record<string, string>;

  /** 図 1 枚。file は ref/ の中の名前、caption は下に添える出典、height はスライドの幅に対する高さ [cqw]。 */
  type Picture = { file: string; caption: string; height: number };

  /** スライドごとの図の並び（左から）。 */
  const FIGURES: Record<string, Picture[]> = {
    response: [
      { file: 'oridginal_neuron.png', caption: '実際のニューロンの膜電位応答（Hodgkin & Huxley 1952）', height: 11 },
      { file: 'yamazaki.png', caption: 'Hodgkin-Huxley モデルの膜電位応答（山﨑・五十嵐 2021）', height: 20 },
    ],
    brain: [
      { file: 'embodied_1.png', caption: 'Kuniyoshi et al. 2023', height: 24 },
      { file: 'embodied_2.png', caption: '', height: 24 },
    ],
    neuron: [{ file: 'pyramidal.png', caption: 'モルモットの CA3 錐体細胞（NeuroMorpho.Org）', height: 15 }],
    compartments: [{ file: 'traub_comp.png', caption: '19 区画のモデル（Traub et al. 1991）', height: 9 }],
  };

  let { name }: { name: keyof typeof FIGURES } = $props();
</script>

<div style="display: flex; justify-content: center; align-items: flex-end; gap: 4cqw;">
  {#each FIGURES[name] as picture (picture.file)}
    {@const url = files[`./ref/${picture.file}`]}
    <figure style="margin: 0; display: flex; flex-direction: column; align-items: center; gap: 0.6cqw;">
      {#if url}
        <img src={url} alt={picture.caption} style="height: {picture.height}cqw; width: auto;" />
      {:else}
        <span style="height: {picture.height}cqw; display: flex; align-items: center;">（図：{picture.file}）</span>
      {/if}
      {#if picture.caption}
        <figcaption style="font-size: 1.6cqw; text-align: center;">{picture.caption}</figcaption>
      {/if}
    </figure>
  {/each}
</div>
