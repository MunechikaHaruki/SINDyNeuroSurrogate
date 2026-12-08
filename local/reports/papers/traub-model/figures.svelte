<!-- svx の report traub-model（../traub-model.svx）が置く図。図の名前 name を受け、その図（操作欄とグラフ）を描く。計算は model.ts。 -->
<script lang="ts">
  import { tex } from '../../../lib/draw/tex.ts';
  import { plot } from '../../../lib/draw/plot.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';
  import { matrixTable } from '../../../lib/draw/matrix.ts';
  import { DENSITY, GATES, REST, V_DOMAIN, gateTraces, orderGates, steady, timeConstant, type Gate } from './model.ts';

  /** 描く図の名前（.paper.yaml の figure）。 */
  let { name }: { name: string } = $props();

  // ---- 時定数の比較 ----
  let readPotential = $state(-40);
  let shownGates = $state<Gate[]>(['m', 'h', 'n']);
  const orderedGates = $derived(orderGates(shownGates));
  const traces = $derived(gateTraces(orderedGates));

  // ---- 区画ごとの密度（原著表3、CA3、mS/cm²）----
  /** DENSITY の行のラベル。 */
  const CURRENTS = [tex`g_\text{Na}`, tex`g_\text{Ca}`, tex`g_\text{DR}`, tex`g_\text{A}`, tex`g_\text{AHP}`, tex`g_\text{C}`];
  /** DENSITY の列のラベル。区画 1〜19 で、9 が細胞体。 */
  const COMPARTMENTS: string[] = [];
  for (let k = 1; k <= 19; k++) COMPARTMENTS.push(k === 9 ? '9<br><small>細胞体</small>' : String(k));
</script>

{#snippet kinetics()}
  <label class="control">
    <span>読む電位 V<output>{`${readPotential} mV（u = ${readPotential - REST}）`}</output></span>
    <input type="range" bind:value={readPotential} min={V_DOMAIN[0]} max={V_DOMAIN[1]} step={1} aria-valuetext={`${readPotential} mV（u = ${readPotential - REST}）`} />
  </label>
  <fieldset class="control">
    <legend>描くゲート</legend>
    <div>
      {#each GATES.map(gate => ({ value: gate, label: gate })) as option (option.value)}
        <label><input type="checkbox" value={option.value} bind:group={shownGates} />{option.label}</label>
      {/each}
    </div>
  </fieldset>
  <figure>
    <figure>
      <figcaption>行き先 <small>x∞(V)</small></figcaption>
      <div {@attach plot(size => lineChart(size, { traces: traces.steady, xDomain: V_DOMAIN, yDomain: [0, 1], xLabel: '膜電位 V (mV)', yLabel: 'x∞', guides: [{ label: '読む電位', tone: 'accent', x: [readPotential] }] }))}></div>
    </figure>
    <figure>
      <figcaption>時定数 <small>τ(V)</small></figcaption>
      <div {@attach plot(size => lineChart(size, { traces: traces.tau, xDomain: V_DOMAIN, yDomain: [0.01, 1000], yScale: 'log', xLabel: '膜電位 V (mV)', yLabel: 'τ (ms)', guides: [{ label: '読む電位', tone: 'accent', x: [readPotential] }] }))}></div>
    </figure>
  </figure>
  <table aria-live="polite">
    <thead><tr><th>ゲート</th><th>{@html tex`x_\infty`}</th><th>{@html tex`\tau`} (ms)</th></tr></thead>
    <tbody>
      {#each orderedGates as gate (gate)}
        <tr><td>{gate}</td><td>{steady(gate, readPotential).toFixed(4)}</td><td>{timeConstant(gate, readPotential).toFixed(4)}</td></tr>
      {/each}
    </tbody>
  </table>
{/snippet}

{#snippet densities()}
  {@html matrixTable({ rows: CURRENTS, columns: COMPARTMENTS, values: DENSITY })}
{/snippet}

{#if name === 'kinetics'}{@render kinetics()}{:else if name === 'densities'}{@render densities()}{/if}
