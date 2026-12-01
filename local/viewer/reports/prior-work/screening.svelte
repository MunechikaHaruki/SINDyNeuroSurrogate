<!-- svx の report prior-work（../prior-work.svx）の、縮約モデル群を足切りする図。figures.svelte が図の名前 name を渡し、その図を描く。計算は隣の TS の Traub（traub.ts）。 -->
<script lang="ts">
  import { equilibria, psiPartitions, type GateName, type Partition } from './traub.ts';

  /** 描く図の名前（prior-work.svx の Figures の name）。 */
  let { name }: { name: string } = $props();

  /** 電位だけで動く 6 ゲート。s,r は Ca 系と一緒に元のまま残す。 */
  const PANEL_GATES: GateName[] = ['m', 'h', 'n', 'a', 'b', 'c'];
  /** φ 群の選び方。φ に入れられるのは m だけ。 */
  const PHI_CHOICES: GateName[][] = [['m'], []];
  /** I₀ = 0 の安定な平衡点（静止電位）。 */
  const REST = equilibria(0)[0]!;

  /** 評価するモデル一つ：φ 群と、残りのゲートの ψ 群の組み分け。式(10)の小さい順、同じなら変数の少ない順。 */
  const models: { phi: GateName[]; partition: Partition }[] = PHI_CHOICES.flatMap(phi =>
    psiPartitions(
      PANEL_GATES.filter(g => !phi.includes(g)),
      REST,
    ).map(partition => ({ phi, partition })),
  ).sort((x, y) => x.partition.worst - y.partition.worst || x.partition.blocks.length - y.partition.blocks.length);

  let epsilon = $state(0.6);
  let shown = $derived(models.filter(m => m.partition.worst <= epsilon));

  /** モデルを「Φ{m}、ψ{h,n}、ψ{a,c}、b」の形に書く。 */
  function modelLabel(m: { phi: GateName[]; partition: Partition }): string {
    const parts: string[] = [];
    if (m.phi.length > 0) parts.push(`Φ{${m.phi.join(',')}}`);
    for (const block of m.partition.blocks) parts.push(block.length === 1 ? block[0]! : `ψ{${block.join(',')}}`);
    return parts.join('、');
  }
</script>

{#if name === 'screening'}
  <label class="control">
    <span>式(10) の目安 ε<output>{epsilon.toFixed(2)}</output></span>
    <input type="range" bind:value={epsilon} min={0.01} max={1} step={0.01} />
  </label>
  <p class="note">式(10) が ε = {epsilon.toFixed(2)} 以下の {shown.length} 通り（全 {models.length} 通り）。静止電位 {REST.toFixed(1)} mV で読む。</p>
  <table>
    <thead><tr><th>群分け</th><th>変数</th><th>式(10)</th></tr></thead>
    <tbody>
      {#each shown as m (modelLabel(m))}
        <tr><td>{modelLabel(m)}</td><td>{m.partition.blocks.length}</td><td>{m.partition.worst > 0 ? m.partition.worst.toPrecision(2) : '—'}</td></tr>
      {/each}
    </tbody>
  </table>
{/if}
