<!-- svx の report kistler-gerstner-van-hemmen（../kistler-gerstner-van-hemmen.svx）が置く図。図の名前 name を受け、その図（操作欄とグラフ）を描く。計算は model.ts。 -->
<script lang="ts">
  import { plot } from '../../../lib/draw/plot.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';

  import { expansionComparison, gammaSweep, hhTrain, kernelCurves, modelGammas, pairTraces, secondOrderTraces, singleResponseTraces, superpositionTraces, thresholdCrossingFigure, thresholdTraces, type ModelRow, type SweepRow } from './model.ts';

  /** 描く図の名前（.paper.yaml の figure）。 */
  let { name }: { name: string } = $props();

  // ---- 補足 足し算と、そのずれ ----
  let secondPulse = $state(4);
  let pairStrength = $state(3);
  const singleResponse = singleResponseTraces();
  const superposition = $derived(superpositionTraces(secondPulse));
  const pairFigure = $derived(pairTraces(pairStrength));

  // ---- 図1 カーネル ----
  const kernelFigure = kernelCurves();

  // ---- 図2 しきい値 ----
  let pulseAmplitude = $state(7.0);
  const thresholdFigure = $derived(thresholdTraces(pulseAmplitude));

  // ---- 図3 揺らぐ電流での HH ----
  let noiseSigma = $state(3);
  const hhFigure = $derived(hhTrain(noiseSigma));

  // ---- 図4〜図6 と 3.2.3 ----
  const secondOrderFigure = secondOrderTraces();
  const expansionFigure = expansionComparison();
  const thresholdCrossing = thresholdCrossingFigure();

  // ---- 図7 発火率ごと ----
  let sweepRows = $state<SweepRow[]>([]);

  function computeSweep(): void {
    sweepRows = gammaSweep();
  }

  // ---- 図8 integrate-and-fire との比較 ----
  let modelRows = $state<ModelRow[]>([]);

  function computeModels(): void {
    modelRows = modelGammas();
  }
</script>

{#snippet impulse()}
  <div {@attach plot(size => lineChart(size, { traces: singleResponse, xDomain: [-2, 30], yDomain: [-0.4, 1.1], xLabel: 'パルスからの時間 s (ms)', yLabel: '膜電位の揺れ (mV)' }))}></div>
{/snippet}

{#snippet sum()}
  <label class="control">
    <span>2 回目のパルスの時刻<output>{`${secondPulse} ms`}</output></span>
    <input type="range" bind:value={secondPulse} min={1} max={15} step={0.5} aria-valuetext={`${secondPulse} ms`} />
  </label>
  <div {@attach plot(size => lineChart(size, { traces: superposition, xDomain: [-2, 30], yDomain: [-0.4, 1.8], xLabel: 't (ms)', yLabel: '膜電位の揺れ (mV)' }))}></div>
{/snippet}

{#snippet pair()}
  <label class="control">
    <span>パルスの強さ<output>{`${pairStrength.toFixed(2)}`}</output></span>
    <input type="range" bind:value={pairStrength} min={0.5} max={7} step={0.25} aria-valuetext={`${pairStrength.toFixed(2)}`} />
  </label>
  <div {@attach plot(size => lineChart(size, { traces: pairFigure, xDomain: [-2, 30], yDomain: [-12, 20], xLabel: 't (ms)', yLabel: '膜電位の揺れ (mV)', guides: [{ label: 'パルス', tone: 'muted', x: [0, 3] }] }))}></div>
{/snippet}

{#snippet kernels()}
  <figure>
    <figcaption>(a) η1</figcaption>
    <div {@attach plot(size => lineChart(size, { traces: kernelFigure.eta, xDomain: [0, 20], xLabel: 't (ms)', yLabel: 'η1 (mV)' }))}></div>
  </figure>
  <figure>
    <figcaption>(b) ε1(1)(Δt + t; t)</figcaption>
    <div {@attach plot(size => lineChart(size, { traces: kernelFigure.eps, xDomain: [-1, 20], yDomain: [-0.3, 1.05], xLabel: 't (ms)', yLabel: 'ε1(1)' }))}></div>
  </figure>
{/snippet}

{#snippet threshold()}
  <label class="control">
    <span>パルスの振幅<output>{`${pulseAmplitude.toFixed(2)} µA/cm²`}</output></span>
    <input type="range" bind:value={pulseAmplitude} min={6.5} max={7.5} step={0.05} aria-valuetext={`${pulseAmplitude.toFixed(2)} µA/cm²`} />
  </label>
  <div {@attach plot(size => lineChart(size, { traces: thresholdFigure, xDomain: [5, 30], yDomain: [-12, 16], xLabel: 't (ms)', yLabel: 'v (mV)', guides: [{ label: 'パルス', tone: 'muted', x: [10, 11] }] }))}></div>
{/snippet}

{#snippet train()}
  <label class="control">
    <span>入力の標準偏差 σ<output>{`${noiseSigma.toFixed(2)} µA/cm²（${hhFigure.rate.toFixed(1)} Hz）`}</output></span>
    <input type="range" bind:value={noiseSigma} min={1.5} max={5} step={0.25} aria-valuetext={`${noiseSigma.toFixed(2)} µA/cm²`} />
  </label>
  <figure>
    <figcaption>入力電流（最初の 1000 ms）</figcaption>
    <div {@attach plot(size => lineChart(size, { traces: hhFigure.input, xDomain: [0, 1000], xLabel: 't (ms)', yLabel: 'I (µA/cm²)' }))}></div>
  </figure>
  <figure>
    <figcaption>(a) 膜電位（最初の 1000 ms）</figcaption>
    <div {@attach plot(size => lineChart(size, { traces: hhFigure.voltage, xDomain: [0, 1000], xLabel: 't (ms)', yLabel: 'v (mV)' }))}></div>
  </figure>
  <figure>
    <figcaption>(b) 発火間隔の分布（20 s）</figcaption>
    <div {@attach plot(size => lineChart(size, { traces: hhFigure.histogram, xDomain: [0, 125], xLabel: 'ISI (ms)', yLabel: '回数' }))}></div>
  </figure>
{/snippet}

{#snippet secondOrder()}
  <div {@attach plot(size => lineChart(size, { traces: secondOrderFigure, xDomain: [0, 20], yDomain: [-0.04, 0.07], xLabel: '1 つ目のパルスからの時間 s (ms)', yLabel: 'ε0(2)' }))}></div>
{/snippet}

{#snippet during()}
  <div {@attach plot(size => lineChart(size, { traces: expansionFigure.during, xDomain: [expansionFigure.peak - 8, expansionFigure.peak + 20], yDomain: [-20, 20], xLabel: 't (ms)', yLabel: 'v (mV)' }))}></div>
{/snippet}

{#snippet afterSpike()}
  <div {@attach plot(size => lineChart(size, { traces: expansionFigure.overview, xDomain: [expansionFigure.peak - 40, expansionFigure.peak + 20], xLabel: 't (ms)', yLabel: 'v (mV)' }))}></div>
  <figure>
    <figure>
      <figcaption>左下：発火の前</figcaption>
      <div {@attach plot(size => lineChart(size, { traces: expansionFigure.before, xDomain: [expansionFigure.peak - 40, expansionFigure.peak - 3], yDomain: [-8, 10], xLabel: 't (ms)', yLabel: 'v (mV)' }))}></div>
    </figure>
    <figure>
      <figcaption>右下：発火の直後</figcaption>
      <div {@attach plot(size => lineChart(size, { traces: expansionFigure.after, xDomain: [expansionFigure.peak, expansionFigure.peak + 20], yDomain: [-20, 12], xLabel: 't (ms)', yLabel: 'v (mV)' }))}></div>
    </figure>
  </figure>
{/snippet}

{#snippet crossing()}
  <div
    {@attach plot(size =>
      lineChart(size, {
        traces: thresholdCrossing.traces,
        xDomain: [thresholdCrossing.peak - 15, thresholdCrossing.peak + 3],
        yDomain: [-8, 30],
        xLabel: 't (ms)',
        yLabel: 'v (mV)',
        guides: [
          { label: 'ϑ = 4.7 mV', tone: 'alert', y: [4.7] },
          { label: '越えた時刻', tone: 'accent', x: [thresholdCrossing.crossing] },
          { label: 'HH の頂点', tone: 'muted', x: [thresholdCrossing.peak] },
        ],
      }),
    )}
  ></div>
{/snippet}

{#snippet sweep()}
  <button onclick={computeSweep}>計算する</button>
  {#if sweepRows.length > 0}
    <table>
      <thead><tr><th>σ (µA/cm²)</th><th>N_HH</th><th>N_SRM</th><th>N_coinc</th><th>Γ</th></tr></thead>
      <tbody>
        {#each sweepRows as row (row.sigma)}
          <tr><td>{row.sigma}</td><td>{row.nHH}</td><td>{row.nSRM}</td><td>{row.coincident}</td><td>{row.gamma.toFixed(3)}</td></tr>
        {/each}
      </tbody>
    </table>
  {/if}
{/snippet}

{#snippet models()}
  <button onclick={computeModels}>計算する</button>
  {#if modelRows.length > 0}
    <table>
      <thead><tr><th>モデル</th><th>Γ</th></tr></thead>
      <tbody>
        {#each modelRows as row (row.label)}
          <tr><td>{row.label}</td><td>{row.gamma.toFixed(3)}</td></tr>
        {/each}
      </tbody>
    </table>
  {/if}
{/snippet}

{#if name === 'impulse'}{@render impulse()}{:else if name === 'sum'}{@render sum()}{:else if name === 'pair'}{@render pair()}{:else if name === 'kernels'}{@render kernels()}{:else if name === 'threshold'}{@render threshold()}{:else if name === 'train'}{@render train()}{:else if name === 'secondOrder'}{@render secondOrder()}{:else if name === 'during'}{@render during()}{:else if name === 'afterSpike'}{@render afterSpike()}{:else if name === 'crossing'}{@render crossing()}{:else if name === 'sweep'}{@render sweep()}{:else if name === 'models'}{@render models()}{/if}
