<!--
  研究報告のスライド（../slide.svx）の、Traub の 19 区画のどこを使ったかの小さい模式図。図のあるページの隅に置き、そのページの「元のモデル」を見せる。
  19 区画を 1 列に並べ（左の c00〜c07 が基部の樹状突起、真ん中が soma、右の c09〜c18 が頂端の樹状突起。研究コードの traub19_name と同じ順）、
  使った区画は黒い枠、置き換えた区画は色で塗り、使っていない区画は灰色の破線で描く。横に添える一言は置く側が書く。
-->
<script lang="ts">
  import { PALETTE } from '../../lib/draw/palette.ts';

  /** used は使った区画（省けば 19 区画全部）、replaced は置き換えた区画。 */
  let { used, replaced }: { used?: string[]; replaced: string[] } = $props();

  /** soma の番号（研究コードの TRAUB19_SOMA）と区画の数。 */
  const SOMA = 8;
  const COUNT = 19;
  /** 区画 1 つの幅と間、soma の幅、高さ（viewBox の単位）。 */
  const WIDTH = 10;
  const GAP = 3;
  const SOMA_WIDTH = 16;
  const HEIGHT = 10;

  /** i 番目の区画の名前（研究コードの traub19_name）。 */
  function nameOf(i: number): string {
    return i === SOMA ? 'soma' : `c${String(i).padStart(2, '0')}`;
  }

  /** 区画を左から並べた位置と幅。 */
  const boxes = $derived.by(() => {
    const out = [];
    let x = 0;
    for (let i = 0; i < COUNT; i++) {
      const name = nameOf(i);
      const width = i === SOMA ? SOMA_WIDTH : WIDTH;
      const isUsed = used === undefined || used.includes(name);
      out.push({ name, x, width, height: i === SOMA ? HEIGHT * 1.4 : HEIGHT, isUsed, isReplaced: replaced.includes(name) });
      x += width + GAP;
    }
    return out;
  });
  const total = $derived(boxes[boxes.length - 1].x + boxes[boxes.length - 1].width);
</script>

<svg viewBox={`-1 -9 ${total + 2} 35`} style="width: 100%; height: auto; display: block;">
  <line x1="0" y1="0" x2={total} y2="0" stroke={PALETTE.line} stroke-width="1" />
  {#each boxes as box (box.name)}
    <rect x={box.x} y={-box.height / 2} width={box.width} height={box.height} rx="2" fill={box.isReplaced ? PALETTE.green : 'white'} stroke={box.isUsed ? PALETTE.ink : PALETTE.neutral} stroke-width={box.isUsed ? 1 : 0.6} stroke-dasharray={box.isUsed ? undefined : '2 1.5'} />
  {/each}
  <text x={boxes[SOMA].x + SOMA_WIDTH / 2} y="22" text-anchor="middle" font-size="11" fill={PALETTE.ink}>soma</text>
</svg>
