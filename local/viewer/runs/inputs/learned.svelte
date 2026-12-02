<!-- 学習した縮約（圧縮器 PCA・AE と右辺 SINDy・UDE）の 1 組。共通の入力の部品（../inputs.svelte）が、詳しく見るモデルがこの系統のときに置く。
  ずれを圧縮と式に分けて見る：潜在ごとに z（原系は列の圧縮器で写した射影、破線は置換系を回した z）と (V, z) 平面、その直下に元の状態を学習した右辺に入れた傾き、
  下に圧縮で元のゲートに戻せるか（戻したゲートと誤差の表）。傾きと圧縮は「何が小さいか」を見るもので、ずれの原因の判定ではない。 -->
<script lang="ts">
  import type { Line, Window } from '../../../../shared/api/common.ts';
  import type { GateRebuild, LearnedPair } from '../../../../shared/api/inputs.ts';
  import { lineChart, pathChart, type Trace } from '../../lib/draw/charts.ts';
  import { gateColor, SERIES } from '../../lib/draw/palette.ts';
  import { plot, type Size } from '../../lib/draw/plot.ts';
  import Card from '../../lib/draw/Card.svelte';
  import { summaryValue } from '../../lib/draw/text.ts';
  import Zoom from './zoom.svelte';

  let {
    pair,
    scope,
    duration,
    onZoom,
    comp,
    targets,
    train,
    onTrain,
  }: {
    pair: LearnedPair;
    /** 見出しの、モデル・区画・掃引の点。 */
    scope: string;
    /** 入力の長さ [ms]。 */
    duration: number;
    onZoom: (zoom: Window) => void;
    /** 比べる区画と、置き換えた区画。 */
    comp: string;
    targets: string[];
    /** モデルが学習した入力と、今の入力がそれか。 */
    train: string | null;
    onTrain: boolean;
  } = $props();

  /**
   * 元のゲート（実線）と、潜在 z から decoder で作り直したゲート（破線）を同じ時間軸に重ねる。色はゲートごとに、区画の型の状態の並び order でほかのページと揃える。
   * 2 本の縦の隙間がその時刻の再構成誤差。
   */
  function rebuiltChart(size: Size, rebuilt: GateRebuild[], order: string[], zoom: [number, number]): Element {
    const several = new Set(rebuilt.map(r => r.comp)).size > 1;
    const name = (r: GateRebuild) => (several ? `${r.gate.toLowerCase()}（${r.comp}）` : r.gate.toLowerCase());
    return lineChart(size, {
      traces: rebuilt.flatMap(r => {
        const color = gateColor(r.gate, order, SERIES);
        return [
          { label: name(r), points: r.original, color },
          { label: `${name(r)} を z から戻したもの`, points: r.rebuilt, color, dashed: true },
        ];
      }),
      xDomain: zoom,
      xLabel: '時間 (ms)',
      yLabel: 'ゲート',
    });
  }


  /** 原系（射影）は実線、置換系は破線。 */
  const traces = (lines: Line[]): Trace[] => lines.map(l => ({ ...l, dashed: !l.label.startsWith('原系') }));
  /** 誤差を振れ幅で割った %。 */
  const share = (e: { rmse: number | null; range: number } | undefined) => (!e || e.rmse === null || e.range === 0 ? '—' : `${((e.rmse / e.range) * 100).toFixed(1)} %`);
</script>

<Card kicker="1 組" title="置き換えた区画は、どこで元からずれるか" subtitle={`${scope}。${onTrain ? '学習データの上' : '学習に無い入力の上'}。潜在ごとに z と、その直下に学習した式の傾き。下に圧縮`}>
  {#snippet controls()}
    <Zoom zoom={pair.zoom} {duration} {onZoom} />
  {/snippet}
  {#if Object.keys(pair.latents).length === 0}
    <p class="note">{comp} は置き換えていないので、潜在は無い。上のカードの「区画」で置き換えた区画（{targets.join('・')}）を選ぶ。</p>
  {:else}
    {@const z = pair.zoom}
    {@const slopes = pair.slopes}
    {#each Object.keys(pair.latents) as name (name)}
      {@const lines = slopes?.lines[name]}
      {@const error = slopes?.error.find(e => e.latent === name)}
      <h4 class="font-mono">{name}</h4>
      <div class="not-prose grid items-start gap-4 lg:grid-cols-[2fr_1fr]">
        <figure>
          <figcaption>z の時間変化 <small>実線：元のモデル（射影）、破線：置換系を回した z</small></figcaption>
          <div {@attach plot(size => lineChart(size, { traces: traces(pair.latents[name]), xDomain: z, xLabel: '時間 (ms)', yLabel: name }))}></div>
        </figure>
        <figure>
          <figcaption>(V, z) 平面 <small>全区間。時刻を消した軌道の形</small></figcaption>
          <div {@attach plot(size => pathChart(size, traces(pair.phases[name] ?? []), '膜電位 V (mV)', name))}></div>
        </figure>
        {#if lines}
          {@const miss = error && error.scale > 0 ? `${((error.rmse / error.scale) * 100).toFixed(0)} %` : '—'}
          <figure>
            <figcaption>学習した式は z の傾きを当てているか <small>実線：元のモデルの z の傾き、破線：同じ時刻の元の状態を学習した式に入れて返ってきた傾き。式の誤差 {miss}（全区間のずれ ÷ 実線の標準偏差）</small></figcaption>
            <div {@attach plot(size => lineChart(size, { traces: lines.map(l => ({ ...l, label: l.label === '正解' ? '元のモデルの z の傾き' : '学習した式が返す傾き', dashed: l.label !== '正解' })), xDomain: z, xLabel: '時間 (ms)', yLabel: 'dz/dt（潜在の単位 / ms）' }))}></div>
          </figure>
        {/if}
      </div>
    {/each}
    {#if !slopes}
      <p class="note">{comp} は膜電位まで同定する形なので、右辺の傾きは比べない。</p>
    {/if}

    <h4>圧縮で元のゲートに戻せるか</h4>
    {#if pair.rebuilt.length === 0}
      <p class="note">{comp} は置き換えていないので、この段は無い。</p>
    {:else}
      <figure>
        <figcaption>群のゲートの時間変化 <small>実線：元のゲート、破線：列の圧縮器で z に落として戻したゲート</small></figcaption>
        <div style:--plot-height="260" {@attach plot(size => rebuiltChart(size, pair.rebuilt, pair.order, z))}></div>
      </figure>
      <table>
        <thead><tr><th>ゲート</th><th>元のゲートが動く幅（最大 − 最小）</th><th>戻したゲートとのずれ（RMSE）</th><th>ずれ ÷ 動く幅</th></tr></thead>
        <tbody>
          {#each pair.errors as e (e.gate)}
            <tr><td class="font-mono">{e.gate.toLowerCase()}</td><td class="font-mono">{summaryValue(e.range)}</td><td class="font-mono">{summaryValue(e.rmse)}</td><td class="font-mono">{share(e)}</td></tr>
          {/each}
        </tbody>
      </table>
      {#if train && !onTrain}
        <p class="note">学習データの上の同じ誤差は、学習した入力 <span class="font-mono">{train}</span> を入力の切り替えで選び、同じ列を見る。</p>
      {/if}
    {/if}
  {/if}
  {#snippet info()}
    <p>元のモデルの z は、元のモデルのゲートをこの列の圧縮器で潜在へ写したもの（射影）で、生データではない。図はどれも同じ時間の範囲を描く（最初は最初の発火の少し前から 50 ms）。</p>
    <p>z の時間変化の破線は、置換系を最初から回したときの z。ずれには、圧縮で消えた分、右辺の誤差、膜電位が違うことの跳ね返り、発火の時刻のずれの積み重ねが全部混ざる。発火する系では最後のものが大きい。(V, z) 平面は時刻を消すので、時刻のずれを除いた軌道の形を比べられる。</p>
    <p>その直下の傾きの図は、置換系を回さず、各時刻の元のモデルの状態をそのまま学習した式（右辺）に入れ、返ってきた dz/dt を元のモデルの z の傾きと比べる。ずれが積み重ならないので、式そのものの誤差だけが見える。上の z がずれ始めた時刻に、ここも外れているかを縦に見比べる。式の誤差は、選んだ点の全区間のずれ（RMSE）を元のモデルの z の傾きの標準偏差で割ったもの。式に渡すゲートは z から戻すので下の圧縮の誤差も入り、元のモデルの傾きが (z, V) だけでは決まらないこともある。</p>
    <p>圧縮の図は、z に落として decoder で戻したゲート。表の誤差は、選んだ点の全区間での戻したゲートと元のゲートの差（RMSE）を、そのゲートが区間で動いた幅（最大 − 最小）で割った %。ゲートごとに動く幅が違うので、ずれを幅で割った最後の列でゲートどうしを比べる。式をどれだけうまく決めても、置換系のゲートはこれより元に近づけない。学習した入力の上の表より大きければ、圧縮器は学習した軌道の外で外れている。</p>
  {/snippet}
</Card>
