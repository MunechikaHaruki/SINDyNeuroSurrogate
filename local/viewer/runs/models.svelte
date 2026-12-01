<!-- モデル 1 本（runs/models/<モデル>/）の部品。実験のページが model のタブの上に置く。モデルの run が持つものだけを出す：組み立て（cell type・形・膜電位へ吸収したゲートと、組んだ学習器と学習した入力の名前）と、組んだ 1 刻みの演算の回数。
  原系との比べ（入力の系列での発火の一致）はこのモデルの run に無いので、入力の部品（inputs.svelte）が持ち、ここは入力の名前だけ。 -->
<script lang="ts">
  import type { ExperimentView, ModelsReply } from '../../../shared/api.ts';
  import { later, SETTLE } from '../lib/app/selection.svelte.ts';
  import Card from '../lib/draw/Card.svelte';
  import { ask } from '../lib/app/api.ts';

  let { view, model, version }: { view: ExperimentView; model: string; version: number } = $props();
  /** このモデルが学習した入力（学習の系列）。 */
  const train = $derived(view.models.find(m => m.name === model)?.train);

  /** 実験の id。実験を読み直すたびに（同じ実験なら）変わらない。 */
  let viewId = $derived(view.id);
  let reply = $state.raw<ModelsReply | string>();
  $effect(() => {
    const request = { experiment: viewId, model };
    void version;
    return later(
      () => ask('models', request),
      value => (reply = value),
      SETTLE,
    );
  });


  /** このモデルで回す入力と、その状態（宣言の順）。 */
  const pairs = $derived(view.pairs.filter(p => p.model === model));
</script>

{#if typeof reply === 'string'}
  <p class="note" aria-live="polite">停止：{reply}</p>
{:else if !reply}
  <p class="note">モデルを読んでいる。</p>
{:else}
  {@const r = reply}
  <Card kicker="モデル" title="組み立て" subtitle={`${r.run.state}・${r.run.run}`}>
    <table>
      <tbody>
        <tr><th scope="row" class="pr-4 !text-left">cell type</th><td class="font-mono">{r.cell}</td></tr>
        <tr><th scope="row" class="pr-4 !text-left">形</th><td class="font-mono">{r.form}</td></tr>
        <tr><th scope="row" class="pr-4 !text-left">膜電位へ吸収</th><td class="font-mono">{r.absorbed.length > 0 ? r.absorbed.join('・') : '無し'}</td></tr>
        {#if train}<tr><th scope="row" class="pr-4 !text-left">学習した入力</th><td><span class="font-mono">{train}</span></td></tr>{/if}
        <tr
          ><th scope="row" class="pr-4 !text-left">学習器</th><td
            >{#each r.parts as name, i (name)}{#if i > 0}・{/if}<span class="font-mono">{name}</span>{/each}</td
          ></tr
        >
      </tbody>
    </table>
    {#snippet info()}
      <p>学習器の中身（KAM の重みと式(10)も）は、このカードの下で学習器を選んで見る。</p>
    {/snippet}
  </Card>

  <Card kicker="モデル" title="演算の回数" subtitle="組んだ 1 刻みの、演算ごとの回数">
    {#if r.cost}
      <table>
        <thead><tr><th>演算</th><th>置換系</th><th>元のモデル</th><th>差</th></tr></thead>
        <tbody>
          {#each r.cost as row (row.op)}
            <tr><td class="font-mono">{row.op}</td><td>{row.surrogate}</td><td>{row.original}</td><td>{row.diff > 0 ? `+${row.diff}` : row.diff}</td></tr>
          {/each}
        </tbody>
      </table>
    {:else}
      <p class="note">モデルをまだ組んでいない。</p>
    {/if}
    {#snippet info()}
      <p>置換系は、群ごとの圧縮器の decode と右辺、膜電位の式、群に入らなかった状態の元の式の和。差が負なら、置き換えで 1 刻みの演算が減った。</p>
    {/snippet}
  </Card>
  {#if pairs.length > 0}
    <p class="note">
      原系との比べは入力ごとに見る：{#each pairs as p, i (p.input)}{#if i > 0}・{/if}<span class="font-mono">{p.input}</span> <small>{p.state}</small>{/each}
    </p>
  {/if}
{/if}
