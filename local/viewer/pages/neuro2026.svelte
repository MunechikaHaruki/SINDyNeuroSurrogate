<!-- 実験群 neuro2026 のページ。NEURO2026 で発表した形を今の研究コードで回し直した結果を、計算する機械からその場で読んで見せる（19 区画の soma を置き換えた系列、学習の系列でない最初の入力）：
  原系との差の表（掃引の点ごとの Γ、発火回数、山の高さの差、最後の山の時刻のずれ）と、点ごとの膜電位（原系と置換系）。発表した形の式と、発表時との比べの表は theory のページ（theory.yaml の NEURO2026 の節）にある。 -->
<script lang="ts" module>
  /** 実験群 neuro2026 の実験の id → 何を回して何を見るかの一文。実験のページの頭に出す。 */
  export const experiments: Record<string, string> = {
    'neuro2026-rerun': 'NEURO2026 で発表した形（6 ゲートを 1 つの AutoEncoder で潜在 5 本へ縮め、右辺を SINDy で同定する。19 区画の軌道で学習する）を今の研究コードで回し直し、19 区画の soma を置き換えて発表時の結果と比べる。',
  };
</script>

<script lang="ts">
  import type { InputsReply } from '../../../shared/api.ts';
  import { lineChart } from '../kit/charts.ts';
  import { plot } from '../kit/plot.ts';
  import Card from '../kit/Card.svelte';
  import { ask } from '../api.ts';
  import type { ExperimentProps } from '../frame/experiment.svelte';

  let { view, version, measures }: ExperimentProps = $props();

  /** 見せる系列：学習の系列でない最初の入力。列はそれを回し終えたモデル。 */
  const trains = $derived(new Set(view.models.map(m => m.train).filter((t): t is string => t !== null)));
  const input = $derived(view.inputs.find(i => !trains.has(i)));
  const models = $derived(view.pairs.filter(p => p.input === input && p.state === 'done').map(p => p.model));

  let reply = $state.raw<InputsReply | string>();
  $effect(() => {
    if (!input || models.length === 0) return;
    const request = { experiment: view.id, input, models: [...models] };
    void version;
    let alive = true;
    ask('inputs', request)
      .then(r => alive && (reply = r))
      .catch(e => alive && (reply = e instanceof Error ? e.message : String(e)));
    return () => (alive = false);
  });

  /** 表のマスの数字。決まらなければ —。 */
  const num = (v: number | null | undefined, digits: number) => (v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(digits));
</script>

{#if typeof reply === 'string'}
  <p class="note">読めなかった：{reply}</p>
{:else if !reply}
  <p class="note">{input ? '読み込み中' : 'この実験は学習の系列でない入力を持たない。'}</p>
{:else}
  {@const r = reply}
  {@const model = r.columns[0]?.model}
  {@const rows = model ? (r.crossings[model] ?? []) : []}
  {@const heads = r.input.param ? r.input.values.map(v => `${v} ${r.input.unit}`) : r.input.points}
  <Card kicker="掃引" title="原系との差の表" subtitle={`${r.input.name}、${r.comp} を置き換え、掃引の点ごとに原系と比べる。`}>
    <table>
      <thead
        ><tr
          ><th>指標</th>{#each heads as head, k (k)}<th>{head}</th>{/each}</tr
        ></thead
      >
      <tbody>
        <tr
          ><td>Γ（Δ = {measures.coincidenceWindow} ms、1 が完全一致）</td>{#each rows as x, k (k)}<td class="font-mono">{x.diverged ? '発散' : num(x.gamma?.value, 2)}</td>{/each}</tr
        >
        <tr
          ><td>発火回数（元 → モデル）</td>{#each rows as x, k (k)}<td class="font-mono">{x.diverged ? '発散' : `${x.count[0]} → ${x.count[1]}`}</td>{/each}</tr
        >
        <tr
          ><td>山の高さの差（mV）</td>{#each rows as x, k (k)}<td class="font-mono">{x.diverged ? '発散' : num(x.peak, 1)}</td>{/each}</tr
        >
        <tr
          ><td>最後の山の時刻のずれ（ms）</td>{#each rows as x, k (k)}<td class="font-mono">{x.diverged ? '発散' : num(x.lastShift, 1)}</td>{/each}</tr
        >
      </tbody>
    </table>
    {#snippet info()}<p>スパイクは 0 mV を上向きに越えた所で数え、山はそのスパイクの最大値。Γ は ±Δ 以内で一致した発火を偶然の一致で補正した割合で、どちらも発火しない点では決まらない（—）。時刻のずれは、両方にある最後のスパイクで測る。</p>{/snippet}
  </Card>
  <Card kicker="点ごと" title="膜電位" subtitle="原系（実線）と置換系（破線）の電位を、掃引の点ごとに並べる。">
    <div class="not-prose grid gap-4 md:grid-cols-2">
      {#each r.points as point, k (k)}
        <figure>
          <figcaption>{heads[k]}</figcaption>
          <div
            {@attach plot(size =>
              lineChart(size, {
                traces: point.voltages.map(v => ({ label: v.model ?? '元のモデル', points: v.points, dashed: v.model !== null })),
                xDomain: [0, r.input.duration],
                xLabel: '時間 (ms)',
                yLabel: 'V (mV)',
                guides: [{ label: '刺激', tone: 'muted', x: r.input.stimulus }],
              }),
            )}
          ></div>
        </figure>
      {/each}
    </div>
    {#snippet info()}<p>縦の点線は刺激の始まりと終わりで、その外は電流が 0 の無刺激の区間である（掃引の 0 の点は、刺激の区間でも電流が 0）。置換系の電位が NaN・無限大か ±1000 mV を超えた列は、その点では描かない。</p>{/snippet}
  </Card>
{/if}
