<!-- svx の report prior-work（../prior-work.svx）の、Traub のゲートの図。figures.svelte が図の名前 name を渡し、ゲートの速さ speed か定常値 steady を電位の関数として描く。計算は隣の traub.ts。 -->
<script lang="ts">
  import { plot } from '../../../lib/draw/plot.ts';
  import { lineChart } from '../../../lib/draw/charts.ts';
  import { gateNames, rates, speed, steady, type Rate } from './traub.ts';

  /** 描く図の名前（prior-work.svx の Figures の name）。 */
  let { name }: { name: string } = $props();

  /** ゲートを描く電位の範囲（mV）。 */
  const DOMAIN: [number, number] = [-100, 60];
  const LABEL = '膜電位 V (mV)';

  /** ゲートごとに、電位の範囲で値 f(レート) を 0.5 mV ごとに描く線。 */
  function traces(f: (rate: Rate) => number) {
    return gateNames.map(gate => {
      const points: { x: number; y: number }[] = [];
      for (let v = DOMAIN[0]; v <= DOMAIN[1]; v += 0.5) points.push({ x: v, y: f(rates(v)[gate]) });
      return { label: gate, points };
    });
  }
</script>

{#if name === 'speed'}
  <div {@attach plot(size => lineChart(size, { traces: traces(speed), xDomain: DOMAIN, xLabel: LABEL, yLabel: 'k (ms⁻¹)', yScale: 'log' }))}></div>
{:else if name === 'steady'}
  <div {@attach plot(size => lineChart(size, { traces: traces(steady), xDomain: DOMAIN, yDomain: [0, 1], xLabel: LABEL, yLabel: '定常値 x̄' }))}></div>
{/if}
