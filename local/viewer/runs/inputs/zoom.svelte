<!-- 1 組の図の時間の範囲（表示の幅と始まり）の操作欄。系統ごとの 1 組の部品（./learned.svelte・./kam.svelte）がカードの操作欄に置く。
  範囲は答えの zoom（計算する機械が決めた今の範囲）を見せ、動かしたら onZoom で入力の部品へ返して頼み直させる。 -->
<script lang="ts" module>
  /** 表示の幅の選択肢 [ms]。 */
  export const ZOOMS = [20, 50, 100, 200, 500];
</script>

<script lang="ts">
  import type { Window } from '../../../../shared/api/common.ts';

  let { zoom, duration, onZoom }: { zoom: Window; /** 入力の長さ [ms]。 */ duration: number; onZoom: (zoom: Window) => void } = $props();
  const width = $derived(zoom[1] - zoom[0]);
</script>

<label class="control"
  >表示の幅 <select value={ZOOMS.find(w => Math.abs(w - width) < 1e-6) ?? width} onchange={e => onZoom([zoom[0], zoom[0] + Number(e.currentTarget.value)])}>
    {#each ZOOMS as w (w)}<option value={w}>{w} ms</option>{/each}
  </select></label
>
<label class="control grow"
  >始まり <output>{zoom[0].toFixed(1)} ms</output>
  <input type="range" min="0" max={Math.max(0, duration - width)} step={width / 10} value={zoom[0]} oninput={e => onZoom([Number(e.currentTarget.value), Number(e.currentTarget.value) + width])} /></label
>
