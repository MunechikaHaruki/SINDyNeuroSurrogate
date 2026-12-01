<!-- svx の report theory（../theory.svx）の NEURO2026 の節の図。図の名前 name を受けて描く：発表した形の 1 刻みを mermaid で。回し直しの結果は Svelte の report（../neuro2026.svelte）がその場で読んで見せる。 -->
<script lang="ts">
  import { mermaid } from '../../lib/draw/mermaid.ts';

  /** 描く図の名前（../theory.svx の NEURO2026 の節の Figures の name）。 */
  let { name }: { name: string } = $props();

  const step = `flowchart LR
    z["潜在 z（5 本）"] -- decoder --> x["6 ゲート<br/>m n c a h b"]
    ca["s r q χ<br/>物理のまま"] --> I["イオン電流 I_ion"]
    x --> I
    I --> dV["dV/dt"]
    z --> theta["Θ(z, V)"]
    dV -. V .-> theta
    theta -- Ξ --> dz["dz/dt"]
  `;
</script>

{#if name === 'step'}
  <figure aria-label="NEURO2026 のモデルの 1 刻み" {@attach mermaid(step)}></figure>
{:else}
  <p class="panel caution">図 {name} は NEURO2026 の図に無い</p>
{/if}
