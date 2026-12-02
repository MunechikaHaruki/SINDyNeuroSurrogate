<!-- まとまり materials の Svelte のページ。Kistler 1997 §3.1 の揺らぐ電流と、prior-work で KAM を試した準周期の電流を、作り方の式とともにパラメータを変えながら作り、
  Traub の単一区画（元の 11 状態系）に入れた膜電位をその場で描く。計算は隣の traub-inputs/model.ts。 -->
<script lang="ts" module>
  import type { Page } from '../../lib/app/report.ts';

  export const page: Page = {
    description: 'Kistler の揺らぐ電流と KAM の準周期の電流を、パラメータを変えて Traub に入れる',
  };
</script>

<script lang="ts">
  import Card from '../../lib/draw/Card.svelte';
  import { plot } from '../../lib/draw/plot.ts';
  import { lineChart } from '../../lib/draw/charts.ts';
  import { eq, tex } from '../../lib/draw/tex.ts';
  import { kamCurrent, kistlerCurrent, respond, type Current } from './traub-inputs/model.ts';

  /** 入れる電流の種類。 */
  let kind = $state<'kistler' | 'kam'>('kistler');
  /** 入力の長さ（ms）。 */
  let duration = $state(500);
  // Kistler の揺らぐ電流
  let kistlerMean = $state(0);
  let sigma = $state(20);
  let interval = $state(2);
  let seed = $state(0);
  // 準周期の電流
  let kamMean = $state(5);
  let amplitude = $state(10);
  let period = $state(80);

  const current = $derived<Current>(kind === 'kistler' ? kistlerCurrent({ mean: kistlerMean, sigma, interval, seed }, duration) : kamCurrent({ mean: kamMean, amplitude, period }));
  const result = $derived.by(() => {
    try {
      return respond(current, duration);
    } catch (e) {
      return e instanceof Error ? e.message : String(e);
    }
  });
  const domain = $derived<[number, number]>([0, duration]);
</script>

<div class="flex flex-col gap-6">
  <Card kicker="入力" title="電流の作り方">
    {#snippet controls()}
      <label class="control">
        <span>電流</span>
        <select bind:value={kind}>
          <option value="kistler">Kistler の揺らぐ電流</option>
          <option value="kam">KAM の準周期の電流</option>
        </select>
      </label>
      {#if kind === 'kistler'}
        <label class="control">
          <span>平均 μ<output>{`${kistlerMean} µA/cm²`}</output></span>
          <input type="range" bind:value={kistlerMean} min={-10} max={20} step={0.5} />
        </label>
        <label class="control">
          <span>標準偏差 σ<output>{`${sigma} µA/cm²`}</output></span>
          <input type="range" bind:value={sigma} min={0} max={40} step={0.5} />
        </label>
        <label class="control">
          <span>節の間隔 Δ<output>{`${interval} ms`}</output></span>
          <input type="range" bind:value={interval} min={0.5} max={20} step={0.5} />
        </label>
        <label class="control">
          <span>乱数の種<output>{seed}</output></span>
          <input type="range" bind:value={seed} min={0} max={20} step={1} />
        </label>
      {:else}
        <label class="control">
          <span>平均 I₀<output>{`${kamMean} µA/cm²`}</output></span>
          <input type="range" bind:value={kamMean} min={-5} max={20} step={0.5} />
        </label>
        <label class="control">
          <span>振幅 A<output>{`${amplitude} µA/cm²`}</output></span>
          <input type="range" bind:value={amplitude} min={0} max={20} step={0.5} />
        </label>
        <label class="control">
          <span>基本の周期 T<output>{`${period} ms`}</output></span>
          <input type="range" bind:value={period} min={10} max={300} step={5} />
        </label>
      {/if}
      <label class="control">
        <span>入力の長さ<output>{`${duration} ms`}</output></span>
        <input type="range" bind:value={duration} min={100} max={1000} step={50} />
      </label>
    {/snippet}

    {#if kind === 'kistler'}
      {@html eq`t_k = k\Delta, \qquad I_k = \mu + \sigma\,\xi_k, \qquad \xi_k \sim \mathcal N(0,1)\ \text{(独立)}`}
      {@html eq`I(t) = I_k + \frac{I_{k+1}-I_k}{\Delta}\,(t-t_k), \qquad t_k \le t < t_{k+1}`}
      <p class="note">
        Δ ごとの節で正規乱数を独立に引き、間を線形補間する（<a href="https://doi.org/10.1162/neco.1997.9.5.1015">Kistler et al. 1997</a> §3.1 は Δ = 2 ms）。 σ が揺らぎの大きさ、Δ が揺らぎの速さを決める。乱数は種から作り直せる。
      </p>
    {:else}
      {@html eq`I(t) = I_0 + \frac{A}{1.5}\left[\sin\frac{2\pi t}{T} + \frac12\sin\frac{2\pi\sqrt2\,t}{T}\right]`}
      <p class="note">
        周期 {@html tex`T`} と {@html tex`T/\sqrt2`} の正弦波を足す。周期の比が無理数なので波形は繰り返さない（準周期）。二つの振幅の和が 1.5 なので、1.5 で割ると {@html tex`|I-I_0|\le A`}。
        {@html tex`A = 0`} で一定電流になる。prior-work で KAM を試した入力（{@html tex`T = 80`} ms）。
      </p>
    {/if}
    <div {@attach plot(size => lineChart(size, { traces: [{ label: 'I(t)', points: typeof result === 'string' ? [] : result.current }], xDomain: domain, xLabel: '時間 (ms)', yLabel: '電流密度 (µA/cm²)' }))}></div>
  </Card>

  <Card kicker="応答" title="Traub の膜電位" subtitle={typeof result === 'string' ? `停止：${result}` : `発火 ${result.spikes.length} 回（0 mV の上向き通過）`}>
    {#if typeof result !== 'string'}
      <div {@attach plot(size => lineChart(size, { traces: [{ label: 'V(t)', points: result.voltage }], xDomain: domain, yDomain: [-100, 60], xLabel: '時間 (ms)', yLabel: '膜電位 (mV)' }))}></div>
    {/if}
    {#snippet info()}
      {@html eq`C\dot V = I(t) - I_{\text{ion}}(V, \lbrace x\rbrace, \chi, q)`}
      <p><a href="#prior-work">prior-work</a> の Traub の単一区画（11 状態）。V = −60 mV の定常状態から無入力で 200 ms 落ち着かせ、t = 0 から I(t) を入れる。</p>
    {/snippet}
  </Card>
</div>
