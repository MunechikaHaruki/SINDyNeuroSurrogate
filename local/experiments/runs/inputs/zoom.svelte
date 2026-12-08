<!-- 図の時間の範囲（表示の幅と始まり）の操作欄。入力のタブ（../inputs.svelte）が上に 1 つだけ置き、タブの図はみなその範囲を描く（whole で幅に入力の全体を足す）。
  範囲は今の範囲 zoom を見せ、動かしたら onZoom で返す。 -->
<script lang="ts" module>
  /** 表示の幅の選択肢 [ms]。 */
  export const ZOOMS = [20, 50, 100, 200, 500];
</script>

<script lang="ts">
  import type { Window } from '../../../../shared/api/common.ts';

  let {
    zoom,
    duration,
    onZoom,
    whole = false,
  }: { zoom: Window; /** 入力の長さ [ms]。 */ duration: number; onZoom: (zoom: Window) => void; /** 幅の選択肢に入力の全体を足すか。 */ whole?: boolean } = $props();
  /** 幅の選択肢。whole なら入力より短い幅と、入力の全体。 */
  const widths = $derived(whole ? [...ZOOMS.filter(w => w < duration), duration] : ZOOMS);
  const width = $derived(zoom[1] - zoom[0]);
</script>

<label class="control"
  >表示の幅 <select value={widths.find(w => Math.abs(w - width) < 1e-6) ?? width} onchange={e => onZoom([zoom[0], zoom[0] + Number(e.currentTarget.value)])}>
    {#each widths as w (w)}<option value={w}>{w === duration && whole ? '全体' : `${w} ms`}</option>{/each}
  </select></label
>
<label class="control grow"
  >始まり <output>{zoom[0].toFixed(1)} ms</output>
  <input type="range" min="0" max={Math.max(0, duration - width)} step={width / 10} value={zoom[0]} oninput={e => onZoom([Number(e.currentTarget.value), Number(e.currentTarget.value) + width])} /></label
>
