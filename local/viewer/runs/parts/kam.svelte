<!-- KAM（Kepler, Abbott & Marder 1992。https://doi.org/10.1007/BF00197717）の学習器 1 本の中身。共通の層（../parts.svelte）が学習器のカードの下に置く。
  KAM は学習しないので、学習データも学習した式も無い。置くのは縮約の式（remote/neurosurrogate/physics/kam.py のとおり）と、群の式(6)の重み α_i と式(10)の左辺だけ。
  群のゲートが発火の間に等価電位でそろうか（原典の図 2）は、入力によるので入力のページの 1 組（../inputs/kam.svelte）が描く。 -->
<script lang="ts">
  import type { PartsReply } from '../../../../shared/api.ts';
  import Card from '../../lib/draw/Card.svelte';
  import { math } from '../../lib/draw/tex.ts';
  import { summaryValue } from '../../lib/draw/text.ts';

  let { r }: { r: PartsReply } = $props();

  /** 等価電位と、ψ からゲートへの戻し方（原典 §2）。 */
  const EQUIVALENT = String.raw`v_i = \bar x_i^{-1}(x_i), \qquad x_i \approx \bar x_i(\psi)`;
  /** ψ の速さ。群のゲートの速さを、膜電位の式への効き D_i で重み付けして ψ の速さへ写す。 */
  const SPEED = String.raw`\dot\psi = \frac{\sum_i D_i\,\dot x_i}{\sum_j D_j\,\bar x_j'(\psi)}, \qquad D_i = \frac{\partial \dot V}{\partial x_i}`;
  /** 式(6)の重み（静止状態で読む）。 */
  const WEIGHT = String.raw`\alpha_i = \frac{D_i\,\bar x_i'(V)}{\sum_j D_j\,\bar x_j'(V)} \tag{6}`;
  /** 式(10)の左辺。k_j = α_j(V) + β_j(V) はゲートの緩和の速さ。 */
  const CRITERION = String.raw`\max_i \frac{\left|\sum_j \alpha_j k_j - k_i\right|}{\sum_j k_j} \tag{10}`;

  const own = $derived(r.compressor.kind === 'kam' ? r.compressor : null);
</script>

{#if own}
  <Card kicker="KAM" title="等価電位で 1 本にまとめる" subtitle={`群のゲート ${r.gates.map(g => g.toLowerCase()).join('・')} → ψ（mV）`}>
    <div class="overflow-x-auto">{@html math(EQUIVALENT, true)}</div>
    <div class="overflow-x-auto">{@html math(SPEED, true)}</div>
    <table>
      <thead><tr><th>ゲート</th><th>重み α_i（式 6）</th></tr></thead>
      <tbody>
        {#each r.gates as gate, i (gate)}
          <tr><td class="font-mono">{gate.toLowerCase()}</td><td class="font-mono">{summaryValue(own.weights[i] ?? null)}</td></tr>
        {/each}
      </tbody>
    </table>
    <p>式(10) の左辺 <span class="font-mono">{summaryValue(own.criterion)}</span>（0 なら群のゲートの速さがそろう）</p>
    {#snippet info()}
      <p>x̄_i はゲートの定常値の曲線。v_i は、ゲートの今の値 x_i が定常値になる膜電位（等価電位）。KAM は群のゲートの等価電位を 1 本の ψ にまとめ、ゲートは ψ での定常値 x̄_i(ψ) に戻す。</p>
      <div class="overflow-x-auto">{@html math(WEIGHT, true)}</div>
      <div class="overflow-x-auto">{@html math(CRITERION, true)}</div>
      <p>重み α_i と式(10) は区画の型の静止状態で読む。α_i が大きいゲートほど ψ を決め、小さいゲートは ψ に引きずられる。k_j はゲートの緩和の速さ α_j(V) + β_j(V)。等価電位がこの入力でそろうかは、入力のページの 1 組で見る。</p>
    {/snippet}
  </Card>
{/if}
