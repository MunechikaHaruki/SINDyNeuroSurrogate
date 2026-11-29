<!-- モデル 1 本（runs/models/<モデル>/）の部品。実験のページが models のタブに置く。モデルの run が持つものだけを出す：組み立て（置換系の 1 刻みの ODE と、細胞・形・膜電位へ吸収したゲートと、組んだ学習器と学習した入力の名前）と、組んだ 1 刻みの演算の回数。
  ODE の学習器の行は、組んだ学習器の答え（runs/parts/）から種類と群のゲートと潜在の数を読んで書く。KAM も学習器で、群ごとの重みと式(10)は学習器の部品にある。
  原系との比べ（入力の系列での発火の一致）はこのモデルの run に無いので、入力の部品（inputs.svelte）が持ち、ここは入力の名前だけ。 -->
<script lang="ts">
  import type { ExperimentView, ModelsReply } from '../../../shared/api.ts';
  import { math } from '../lib/tex.ts';
  import { modelTex, type Learner } from './parts.ts';
  import { later, SETTLE } from '../lib/selection.svelte.ts';
  import Card from '../lib/Card.svelte';
  import { ask } from '../lib/api.ts';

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

  /** 組んだ学習器の、式に要るもの（群の順）。学習器の答えから読む（区画を選ばずに頼む）。 */
  let learners = $state.raw<Learner[] | string>();
  $effect(() => {
    if (typeof reply !== 'object') return;
    const names = reply.parts;
    learners = undefined;
    return later(
      () =>
        Promise.all(
          names.map(async part => {
            const p = await ask('parts', { experiment: viewId, part, comps: [] });
            return { compressor: p.compressor.kind, rhs: p.rhs.kind, gates: p.gates, latents: p.latents.length };
          }),
        ),
      value => (learners = value),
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
    {#if typeof learners === 'string'}
      <p class="note">学習器を読めない：{learners}</p>
    {:else if learners}
      <div class="overflow-x-auto">{@html math(modelTex(learners, r.absorbed, r.cell), true)}</div>
    {/if}
    <table>
      <tbody>
        <tr><th scope="row" class="pr-4 !text-left">細胞</th><td class="font-mono">{r.cell}</td></tr>
        <tr><th scope="row" class="pr-4 !text-left">形</th><td class="font-mono">{r.form}</td></tr>
        <tr><th scope="row" class="pr-4 !text-left">膜電位へ吸収</th><td class="font-mono">{r.absorbed.length > 0 ? r.absorbed.join('・') : '無し'}</td></tr>
        {#if train}<tr><th scope="row" class="pr-4 !text-left">学習した入力</th><td><span class="font-mono">{train}</span></td></tr>{/if}
        <tr
          ><th scope="row" class="pr-4 !text-left">parts</th><td
            >{#each r.parts as name, i (name)}{#if i > 0}・{/if}<span class="font-mono">{name}</span>{/each}</td
          ></tr
        >
      </tbody>
    </table>
    {#snippet info()}
      <p>置換系の 1 刻みの ODE。群ごとに、潜在の微分と decoder で作り直す群のゲートの 2 行を並べ（潜在の下付きは群の番号）、膜電位へ吸収したゲートは定常値 x̄(V) に置く。最後が細胞の膜電位の式で、ハットの付いたゲートが置き換えたもの。群に入らない状態は元のモデルの式のまま動く。前進 Euler で潜在と元の状態を 1 刻み進める。</p>
      <p>学習器の中身（KAM の重みと式(10)も）は学習器のページにある。初期値の潜在は、静止状態のゲートを encoder で写したもの。</p>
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
