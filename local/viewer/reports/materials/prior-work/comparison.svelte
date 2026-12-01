<!-- svx の report prior-work（../prior-work.svx）の、Traub で KAM を試す図。figures.svelte が図の名前 name を渡し、その図を描く：群分けを選ぶ grouping と、元モデルと縮約を同じ入力で積分して膜電位と一致率 Γ で比べる comparison。状態は state.svelte.ts の一つを図の間で共有する。 -->
<script lang="ts">
  import { onMount } from 'svelte';
  import { plot } from '../../../lib/draw/plot.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';
  import { initial } from './traub.ts';
  import { ALPHA0_OPTIONS, comparison as s, DELTA, REST, duration, groupingLabel, partitionLabel, PHI_CANDIDATES, variableCount } from './state.svelte.ts';

  /** 描く図の名前（prior-work.svx の Figures の name）。 */
  let { name }: { name: string } = $props();

  onMount(() => s.start());

  /** 発火の時刻の並びを短く書く。 */
  const times = (list: number[]) => list.map(t => t.toFixed(1)).join(', ') || 'なし';
</script>

{#if name === 'grouping'}
  <div class="controls">
    <fieldset class="control" disabled={s.busy}>
      <legend>φ 群（膜電位と一緒にまとめる）</legend>
      <div>
        {#each PHI_CANDIDATES as gate (gate)}<label><input type="checkbox" value={gate} bind:group={s.phiChosen} />{gate}</label>{/each}
      </div>
    </fieldset>
    <label class="control">
      <span>φ 群の重み α₀</span>
      <select bind:value={s.alpha0} disabled={s.busy || s.grouping.phi.length === 0}>
        {#each ALPHA0_OPTIONS as option (option.value)}<option value={option.value}>{option.label}</option>{/each}
      </select>
    </label>
    <label class="control">
      <span>式(10) の目安 ε<output>{s.epsilon.toFixed(2)}</output></span>
      <input type="range" bind:value={s.epsilon} min={0.01} max={1} step={0.01} disabled={s.busy} />
    </label>
  </div>
  <p class="note">{groupingLabel(s.grouping)}：6 ゲート → {variableCount(s.grouping)} 変数、全体で {initial(s.grouping).length} 状態。残りの {s.psiGates.join(', ')} の組み分けのうち、静止電位 {REST.toFixed(1)} mV で式(10)が ε 以下の {s.validPartitions.length} 通り。</p>
  <table>
    <thead><tr><th>選ぶ</th><th>組み分け</th><th>変数</th><th>式(10)</th></tr></thead>
    <tbody>
      {#each s.validPartitions as p (p.key)}
        <tr>
          <td><input type="radio" name="partition" value={p.key} bind:group={s.partitionKey} disabled={s.busy} aria-label={partitionLabel(p)} /></td>
          <td>{partitionLabel(p)}</td>
          <td>{p.blocks.length}</td>
          <td>{p.worst > 0 ? p.worst.toPrecision(2) : '—'}</td>
        </tr>
      {/each}
    </tbody>
  </table>
{:else if name === 'comparison'}
  <div class="controls">
    <label class="control">
      <span>平均電流密度 I₀<output>{`${s.mean} µA/cm²`}</output></span>
      <input type="range" bind:value={s.mean} min={0} max={20} step={0.5} disabled={s.busy} />
    </label>
    <label class="control">
      <span>入力振幅 A<output>{`${s.amplitude} µA/cm²`}</output></span>
      <input type="range" bind:value={s.amplitude} min={0} max={20} step={0.5} disabled={s.busy} />
    </label>
    <label class="control">
      <span>表示開始<output>{`${s.windowStart} ms`}</output></span>
      <input type="range" bind:value={s.windowStart} min={0} max={450} step={10} />
    </label>
    <label class="control">
      <span>表示幅<output>{`${Math.min(s.windowLength, duration - s.windowStart)} ms`}</output></span>
      <input type="range" bind:value={s.windowLength} min={50} max={500} step={50} />
    </label>
    <button type="button" onclick={() => void s.run()} disabled={s.busy}>{s.busy ? '計算中…' : 'この入力と群分けで計算'}</button>
  </div>
  {#if s.error}
    <p class="note" aria-live="polite">停止：{s.error}</p>
  {:else if s.result && s.score}
    {@const r = s.result}
    {@const score = s.score}
    <p class="note" aria-live="polite">
      {groupingLabel(r.grouping)}、I₀ = {r.config.mean}、A = {r.config.amplitude}。発火 {score.original} 回／{score.model} 回、±{DELTA} ms で一致 {score.matched} 回、<strong>Γ = {Number.isNaN(score.gamma) ? '—（どちらも発火しない）' : score.gamma.toFixed(2)}</strong>。{#if s.pending}設定が変わりました。計算で反映します。{/if}
    </p>
    <div {@attach plot(size => lineChart(size, { traces: s.voltageTraces(), xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [-80, 60], yLabel: '膜電位 (mV)' }))}></div>
    <details>
      <summary>発火の時刻 (ms)</summary>
      <p class="note">元モデル：{times(score.originalTimes)}。縮約：{times(score.modelTimes)}。</p>
    </details>
  {:else}
    <p class="note">{s.busy ? '計算しています。' : '「計算」で積分する。'}</p>
  {/if}
{/if}
