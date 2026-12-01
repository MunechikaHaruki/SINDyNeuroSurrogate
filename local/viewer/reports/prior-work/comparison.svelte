<!-- svx の report prior-work（../prior-work.svx）の、群分けを選んで縮約と比べる図。figures.svelte が図の名前 name を渡し、その図を描く。群分け・入力・積分の結果は state.svelte.ts の一つの状態を図の間で共有する。 -->
<script lang="ts">
  import { onMount } from 'svelte';
  import { plot } from '../../lib/draw/plot.ts';
  import { lineChart } from '../../lib/draw/charts.ts';
  import { input, initial, spikes } from './traub.ts';
  import { ALPHA0_OPTIONS, comparison as s, duration, firstFailures, groupingLabel, PANEL_GATES, partitionLabel, PHI_CANDIDATES, variableCount, verdictSummary, type Variable } from './state.svelte.ts';

  /** 描く図の名前（prior-work.svx の Figures の name）。 */
  let { name }: { name: string } = $props();

  const VARIABLES: Variable[] = ['V', ...PANEL_GATES];
  const zeroLine = { label: '0', tone: 'muted' as const, y: [0] };
  const oneLine = { label: '1', tone: 'muted' as const, y: [1] };

  onMount(() => s.start());
</script>

{#snippet inputControls()}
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
    <button type="button" onclick={() => void s.run()} disabled={s.busy}>{s.busy ? '計算中…' : 'この入力で計算'}</button>
    <button type="button" onclick={() => void s.run(1e-9)} disabled={s.busy}>精度を上げて計算</button>
  </div>
  <p class="note" aria-live="polite">
    {#if s.busy}計算しています。
    {:else if s.error}停止：{s.error}
    {:else if s.result}表示中 I₀ = {s.result.config.mean}、A = {s.result.config.amplitude}、相対許容誤差 {s.result.tolerance.toExponential(0)}。{#if s.pending}設定が変わりました。計算で反映します。{/if}
    {/if}
  </p>
{/snippet}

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
  <p class="note">{groupingLabel(s.grouping)}：6 ゲート → {variableCount(s.grouping)} 変数、全体で {initial(s.grouping).length} 状態。残りの {s.psiGates.join(', ')} の組み分けのうち、式(10)が ε 以下の {s.validPartitions.length} 通り。</p>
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
  {#if s.psiChecks.length > 0}
    <table>
      <thead><tr><th>ψ 群</th><th>ゲート</th><th>判定量</th><th>ε 以下</th></tr></thead>
      <tbody>
        {#each s.psiChecks as check (check.names.join(','))}
          {#each check.names as gate, i (gate)}
            <tr><td>{i === 0 ? `ψ{${check.names.join(',')}}` : ''}</td><td>{gate}</td><td>{check.consistency[i]!.toPrecision(3)}</td><td>{check.consistency[i]! <= s.epsilon ? '○' : '×'}</td></tr>
          {/each}
        {/each}
      </tbody>
    </table>
  {/if}
{:else if name === 'input'}
  {@render inputControls()}
  {#if s.result}
    {@const r = s.result}
    <div {@attach plot(size => lineChart(size, { traces: [{ label: '入力', points: r.full.map(p => ({ x: p.time, y: input(p.time, r.config) })) }], xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [-20, 40], yLabel: '入力 (µA/cm²)' }))}></div>
  {/if}
{:else if name === 'trajectory'}
  <fieldset class="control">
    <legend>見る変数</legend>
    <div>
      {#each VARIABLES as v (v)}<label><input type="checkbox" value={v} bind:group={s.shown} />{v}</label>{/each}
    </div>
  </fieldset>
  {#if s.groupCheck}<p class="note">{verdictSummary(s.groupCheck.durations)}</p>{/if}
  {#if s.result && s.shown.length > 0}
    <figure>
      <figcaption>ゲートの値</figcaption>
      {#if s.gates.length > 0}
        <div {@attach plot(size => lineChart(size, { traces: s.gateTraces(), xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [0, 1], yLabel: 'ゲート値' }))}></div>
      {:else}
        <p class="note">ゲートを選ぶとここに出る。</p>
      {/if}
    </figure>
    <figure>
      <figcaption>等価電位</figcaption>
      <div {@attach plot(size => lineChart(size, { traces: s.equivalentTraces(), xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [-100, 60], yLabel: '電位 (mV)' }))}></div>
    </figure>
    <figure>
      <figcaption>{s.withVoltage ? '感度 ∂F/∂v（φ 群として）' : '重み α（ψ 群として）'}</figcaption>
      {#if s.groupCheck}
        {@const check = s.groupCheck}
        <div {@attach plot(size => lineChart(size, s.withVoltage ? { traces: s.groupTraces(), xDomain: s.domain, xLabel: '時間 (ms)', yLabel: '∂F/∂v (mS/cm²)', guides: [zeroLine] } : { traces: s.groupTraces(), xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [-0.5, 1.5], yLabel: '重み α', guides: [zeroLine, oneLine] }))}></div>
        <p class="note">{firstFailures(s.result.full, check.checks) || '入力の 500 ms を通して、条件 1,2 を満たす。'}</p>
      {:else}
        <p class="note">{s.withVoltage ? 'V と一緒にゲートを 1 つ以上' : 'ゲートを 2 つ以上'}選ぶと判定する。</p>
      {/if}
    </figure>
  {/if}
{:else if name === 'comparison'}
  {#if s.result}
    {@const r = s.result}
    <p class="note">{groupingLabel(r.grouping)}。発火 {spikes(r.full).length} 回／{spikes(r.reduced).length} 回、電位 RMSE {s.difference('v').toFixed(2)} mV。</p>
    <div {@attach plot(size => lineChart(size, { traces: s.traces('v'), xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [-80, 60], yLabel: '膜電位 (mV)' }))}></div>
    <details>
      <summary>Ca 状態 χ と AHP ゲート q も比べる</summary>
      <figure>
        <figcaption>Ca 状態 χ <small>RMSE {s.difference('chi').toFixed(3)}</small></figcaption>
        <div {@attach plot(size => lineChart(size, { traces: s.traces('chi'), xDomain: s.domain, xLabel: '時間 (ms)', yLabel: 'χ（実装単位）' }))}></div>
      </figure>
      <figure>
        <figcaption>AHP ゲート q <small>RMSE {s.difference('q').toFixed(5)}</small></figcaption>
        <div {@attach plot(size => lineChart(size, { traces: s.traces('q'), xDomain: s.domain, xLabel: '時間 (ms)', yDomain: [0, 1], yLabel: 'q' }))}></div>
      </figure>
      <p class="note">
        発火の時刻 (ms)。元モデル：{spikes(r.full)
          .map(t => t.toFixed(2))
          .join(', ') || 'なし'}。縮約：{spikes(r.reduced)
          .map(t => t.toFixed(2))
          .join(', ') || 'なし'}。
      </p>
    </details>
  {:else}
    <p class="note">{s.busy ? '計算しています。' : s.error ? `停止：${s.error}` : '入力の図の「この入力で計算」で積分する。'}</p>
  {/if}
{/if}
