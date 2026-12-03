<!-- ゲートが 3 本の学習器の、ゲート空間の 3D の図（learned.svelte の圧縮のカードが、群のゲートが 3 本のときだけ 2D の代わりに置く）。
  3 本とも同じ範囲・同じ縮尺の立方体に、青い細線で学習データの軌道、赤い太線で圧縮の軸（decoder の曲線）、点と数字で軸の上の z の目盛りを描く。
  目盛りの数字は 1 つおき（ends なら両端だけ）。ドラッグで回し、ホイールで拡大する。中身の計算は learned.ts の space3d。 -->
<script lang="ts">
  import { Canvas, T } from '@threlte/core';
  import { HTML, OrbitControls } from '@threlte/extras';
  import * as THREE from 'three';
  import type { GateSpace } from '../../../../shared/api/model.ts';
  import { PALETTE } from '../../lib/draw/palette.ts';
  import { space3d, type Point3 } from './learned.ts';

  /** space は学習器のゲート空間（点はゲート 3 本の組）、labels は群のゲートの名前（点の並びと同じ順）、box は枠の高さのクラス、ends なら目盛りの数字を両端だけにし（スライド）、small と large は数字と名前の字の大きさのクラス（スライドはスライドの幅に比例させる）。 */
  let {
    space,
    labels,
    box = 'h-[28rem]',
    ends = false,
    small = 'text-xs',
    large = 'text-sm',
  }: { space: GateSpace; labels: string[]; box?: string; ends?: boolean; small?: string; large?: string } = $props();

  /** 圧縮の軸を目盛りで等分する数（2D の図と同じ）。 */
  const TICKS = 8;

  const view = $derived(space3d(space, TICKS));

  /** 点の列を 1 本の折れ線にする。ゲートの 1・2・3 本目を three の x・y（上）・z に当てる。 */
  function polyline(points: Point3[], color: string, opacity: number): THREE.Line {
    const vectors = [];
    for (const p of points) vectors.push(new THREE.Vector3(p.x, p.y, p.z));
    const geometry = new THREE.BufferGeometry().setFromPoints(vectors);
    const material = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
    return new THREE.Line(geometry, material);
  }

  const trails = $derived(view.trails.map(t => polyline(t.points, PALETTE.blue, 0.6)));
  const axes = $derived(view.axes.map(a => polyline(a.points, PALETTE.rust, 1)));
  /** 圧縮の軸は線の太さが効かない（WebGL）ので、細い管で太く見せる。 */
  const tubes = $derived(
    view.axes.flatMap(a => {
      if (a.points.length < 2) return [];
      const vectors = [];
      for (const p of a.points) vectors.push(new THREE.Vector3(p.x, p.y, p.z));
      return [new THREE.TubeGeometry(new THREE.CatmullRomCurve3(vectors), 128, 0.012, 8, false)];
    }),
  );
  const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2, 2, 2)), new THREE.LineBasicMaterial({ color: PALETTE.line }));

  /** 目盛りの z の見出し（有効 2 桁）。 */
  const tickLabel = (z: number) => String(Number(z.toPrecision(2)));
  /** 範囲の端の値の見出し。 */
  const edge = (v: number) => String(Number(v.toPrecision(2)));
</script>

<div class="{box} w-full overflow-hidden rounded-md border border-line bg-white">
  <Canvas>
    <T.PerspectiveCamera makeDefault position={[3.3, 2.3, 3.7]} fov={40}>
      <OrbitControls enableDamping target={[0, 0, 0]} />
    </T.PerspectiveCamera>
    <T is={frame} />
    {#each trails as line, i (i)}<T is={line} />{/each}
    {#each axes as line, i (i)}<T is={line} />{/each}
    {#each tubes as geometry, i (i)}
      <T.Mesh {geometry}><T.MeshBasicMaterial color={PALETTE.rust} /></T.Mesh>
    {/each}
    {#each view.axes as axis (axis.latent)}
      {#each axis.ticks as tick, i (i)}
        <T.Mesh position={[tick.x, tick.y, tick.z]}>
          <T.SphereGeometry args={[0.025, 12, 12]} />
          <T.MeshBasicMaterial color={PALETTE.rust} />
        </T.Mesh>
        {#if ends ? i === 0 || i === axis.ticks.length - 1 : i % 2 === 0}<HTML position={[tick.x, tick.y, tick.z]}><span class="pointer-events-none ml-2 {small} whitespace-nowrap text-rust">{tickLabel(tick.value)}</span></HTML>{/if}
      {/each}
      {@const end = axis.points[axis.points.length - 1]}
      {#if end}<HTML position={[end.x, end.y, end.z]}><span class="pointer-events-none -mt-6 block {small} font-semibold whitespace-nowrap text-rust">{axis.latent.split('.').pop()} →</span></HTML>{/if}
    {/each}
    <!-- 軸の名前と範囲の端：ゲートの 1 本目は手前下の辺、2 本目は左手前の縦の辺、3 本目は右下の辺 -->
    <HTML position={[0, -1.12, 1.12]}><span class="pointer-events-none {large} text-ink">{labels[0]}</span></HTML>
    <HTML position={[-1, -1.12, 1.12]}><span class="pointer-events-none {small} text-muted-foreground">{edge(view.domain[0])}</span></HTML>
    <HTML position={[1, -1.12, 1.12]}><span class="pointer-events-none {small} text-muted-foreground">{edge(view.domain[1])}</span></HTML>
    <HTML position={[-1.12, 0, 1.12]}><span class="pointer-events-none {large} text-ink">{labels[1]}</span></HTML>
    <HTML position={[-1.12, 1, 1.12]}><span class="pointer-events-none {small} text-muted-foreground">{edge(view.domain[1])}</span></HTML>
    <HTML position={[1.12, -1.12, 0]}><span class="pointer-events-none {large} text-ink">{labels[2]}</span></HTML>
    <HTML position={[1.12, -1.12, -1]}><span class="pointer-events-none {small} text-muted-foreground">{edge(view.domain[1])}</span></HTML>
  </Canvas>
</div>
