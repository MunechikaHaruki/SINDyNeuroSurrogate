<!-- svx の report kepler-abbott-marder（../kepler-abbott-marder.svx）が置く図。図の名前 name を受け、その図（操作欄とグラフ）を描く。計算は model.ts。 -->
<script lang="ts">
  import { plot } from '../../../lib/draw/plot.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';
  import * as model from './model.ts';

  /** 描く図の名前（.paper.yaml の figure）。 */
  let { name }: { name: string } = $props();

  function signed(x: number, digits = 1): string {
    const rounded = Number(x.toFixed(digits));
    return rounded > 0 ? `+${rounded.toFixed(digits)}` : rounded.toFixed(digits);
  }

  // ---- 等価電位 ----
  const V_DOMAIN = model.V_DOMAIN;
  let inverseGate = $state<model.Gate>('h');
  let gateValue = $state(0.3);
  let membranePotential = $state(-40);

  const steadyCurve = $derived([{ label: inverseGate, points: model.steadyPoints(inverseGate, V_DOMAIN) }]);
  const readEquivalent = $derived(model.equivalentPotential(inverseGate, gateValue));
  const readVelocity = $derived(model.equivalentVelocity(inverseGate, membranePotential, readEquivalent));

  // ---- 重み付き平均とずれ ----
  let potentialH = $state(-50);
  let potentialN = $state(-30);
  let weightH = $state(0.4);

  const lever = $derived({ potentialH, potentialN, weightH });
  const weightN = $derived(model.weightN(lever));
  const recovery = $derived(model.recovery(lever));
  const deviationH = $derived(model.deviationH(lever));
  const deviationN = $derived(model.deviationN(lever));
  const weightedDeviation = $derived(model.weightedDeviation(lever));

  /** 各ゲートを、等価電位の位置に重みの高さで立てた棒にする。 */
  const leverTraces = $derived([
    {
      label: `h（重み ${weightH.toFixed(2)}）`,
      points: [
        { x: potentialH, y: 0 },
        { x: potentialH, y: weightH },
      ],
    },
    {
      label: `n（重み ${weightN.toFixed(2)}）`,
      points: [
        { x: potentialN, y: 0 },
        { x: potentialN, y: weightN },
      ],
    },
  ]);
</script>

{#snippet inverseCurve()}
  <label class="control">
    <span>ゲート</span>
    <select bind:value={inverseGate}>
      {#each [{ value: 'm', label: 'm（右上がり）' }, { value: 'h', label: 'h（右下がり）' }, { value: 'n', label: 'n（右上がり）' }] as option (option.value)}
        <option value={option.value}>{option.label}</option>
      {/each}
    </select>
  </label>
  <label class="control">
    <span>ゲート値 x<output>{gateValue.toFixed(2)}</output></span>
    <input type="range" bind:value={gateValue} min={0.02} max={0.98} step={0.01} aria-valuetext={gateValue.toFixed(2)} />
  </label>
  <label class="control">
    <span>膜電位 V<output>{`${membranePotential} mV`}</output></span>
    <input type="range" bind:value={membranePotential} min={-100} max={40} step={1} aria-valuetext={`${membranePotential} mV`} />
  </label>
  <div
    {@attach plot(size =>
      lineChart(size, {
        traces: steadyCurve,
        xDomain: V_DOMAIN,
        yDomain: [0, 1],
        xLabel: '電位 (mV)',
        yLabel: '定常値 x̄',
        guides: [
          { label: 'ゲート値 x', tone: 'muted', y: [gateValue] },
          { label: '等価電位 v', tone: 'accent', x: [readEquivalent] },
          { label: '膜電位 V', tone: 'alert', x: [membranePotential] },
        ],
      }),
    )}
  ></div>
  <p class="reading" aria-live="polite">v = {signed(readEquivalent)} mV、V − v = {signed(membranePotential - readEquivalent)} mV、dv/dt = {signed(readVelocity, 2)} mV/ms</p>
{/snippet}

{#snippet weightedMean()}
  <label class="control">
    <span>v_h<output>{`${potentialH} mV`}</output></span>
    <input type="range" bind:value={potentialH} min={-90} max={-10} step={1} aria-valuetext={`${potentialH} mV`} />
  </label>
  <label class="control">
    <span>v_n<output>{`${potentialN} mV`}</output></span>
    <input type="range" bind:value={potentialN} min={-90} max={-10} step={1} aria-valuetext={`${potentialN} mV`} />
  </label>
  <label class="control">
    <span>重み α_h（α_n = 1 − α_h）<output>{weightH.toFixed(2)}</output></span>
    <input type="range" bind:value={weightH} min={0} max={1} step={0.05} aria-valuetext={weightH.toFixed(2)} />
  </label>
  <div {@attach plot(size => lineChart(size, { traces: leverTraces, xDomain: [-100, 0], yDomain: [0, 1], xLabel: '等価電位 (mV)', yLabel: '重み α', guides: [{ label: 'ψ', tone: 'accent', x: [recovery] }] }))}></div>
  <p class="reading" aria-live="polite">ψ = {signed(recovery)} mV、δ_h = {signed(deviationH)} mV、δ_n = {signed(deviationN)} mV、α_h δ_h + α_n δ_n = {signed(weightedDeviation, 2)}</p>
{/snippet}

{#if name === 'inverseCurve'}{@render inverseCurve()}{:else if name === 'weightedMean'}{@render weightedMean()}{/if}
