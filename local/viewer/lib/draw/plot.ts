// Observable Plot の図を描く土台。描くのは Svelte 標準の {@attach} で、図は空の要素に plot を付け、大きさから図を作る関数を渡す。
//
//   <div {@attach plot(({ width }) => Plot.plot({ ...PLOT_BASE, width, marks: [Plot.dot(points, { x: 'x', y: 'y' })] }))}></div>
//
// 図は読んだ状態が変わるか、幅が変わると描き直す。高さの目安は CSS 変数 --plot-height（置いた画面が決める）。
// 地の書式は PLOT_BASE、補助線は guideMarks。決まった形の図（折れ線、平面、ラスター、符号の棒）は ./charts.ts。
import * as Plot from '@observablehq/plot';
import type { Attachment } from 'svelte/attachments';
import { PALETTE } from './palette.ts';

/** 図を置く場所の大きさ。width は置いた要素の幅、height は描画域の高さの目安。 */
export type Size = { width: number; height: number };

/** 要素に Plot の図を描く。draw が読んだ状態が変わると描き直し、幅が変わると描き直す。 */
export function plot(draw: (size: Size) => Element): Attachment<HTMLElement> {
  return node => {
    const size = (width: number): Size => ({
      width,
      height: Number(getComputedStyle(node).getPropertyValue('--plot-height')) || 250,
    });
    let width = node.clientWidth || 640;
    node.replaceChildren(draw(size(width)));
    const observer = new ResizeObserver(([entry]) => {
      const next = Math.round(entry!.contentRect.width);
      if (next === width || next === 0) return;
      width = next;
      node.replaceChildren(draw(size(width)));
    });
    observer.observe(node);
    // 片付けで図を消さない。描き直す前に空にすると、ページが一瞬縮んで表示位置が飛ぶ。古い図は次の replaceChildren が入れ替える
    return () => observer.disconnect();
  };
}

/** 図の地。背景は透明で、字体は置いた場所に合わせ、軸の名前は矢印なしで中央に置く。 */
export const PLOT_STYLE = { background: 'transparent', fontFamily: 'inherit', fontSize: '12px' };
export const PLOT_BASE = { style: PLOT_STYLE, marginLeft: 65, marginRight: 20, marginTop: 30, marginBottom: 40 };
/** 軸の名前。矢印なしで中央に置く。 */
export const axis = (label: string) => ({ label, labelAnchor: 'center', labelArrow: 'none' }) as const;

/** 補助線の種類ごとの色と破線。 */
const TONES = {
  muted: { stroke: PALETTE.neutral, dash: '2 3' },
  accent: { stroke: PALETTE.sky, dash: '6 3' },
  alert: { stroke: PALETTE.violet, dash: '6 3' },
};

/** 細い補助線。x は縦線、y は横線の位置。 */
export type Guide = { label: string; tone: keyof typeof TONES; x?: number[]; y?: number[] };

/** 縦線の名前を積む 1 段の高さ。 */
const ROW = 14;

/**
 * 補助線の印と、縦線の名前を積むために上に足す高さ（top）。
 * 縦線は範囲 xDomain の外を描かず、名前は枠の上に種類ごとに段をずらして左端の 1 本にだけ書く。横線の名前は右端。
 */
export function guideMarks(
  guides: readonly Guide[],
  xDomain: readonly [number, number],
): { marks: Plot.Markish[]; top: number } {
  const vertical = guides
    .map(g => ({ ...g, x: (g.x ?? []).filter(v => v >= xDomain[0] && v <= xDomain[1]) }))
    .filter(g => g.x.length > 0);
  const horizontal = guides.filter(g => (g.y?.length ?? 0) > 0);
  const line = (g: Guide) => ({ stroke: TONES[g.tone].stroke, strokeWidth: 1.2, strokeDasharray: TONES[g.tone].dash });
  const label = (g: Guide) => ({ text: () => g.label, fill: TONES[g.tone].stroke, fontSize: 11 });
  return {
    marks: [
      ...vertical.flatMap((g, row) => [
        Plot.ruleX(g.x, line(g)),
        Plot.text([Math.min(...g.x)], {
          x: (v: number) => v,
          frameAnchor: 'top',
          lineAnchor: 'bottom',
          dy: -4 - ROW * row,
          ...label(g),
        }),
      ]),
      ...horizontal.flatMap(g => [
        Plot.ruleY(g.y!, line(g)),
        Plot.text(g.y!, {
          y: (v: number) => v,
          frameAnchor: 'right',
          textAnchor: 'end',
          lineAnchor: 'bottom',
          dy: -3,
          ...label(g),
        }),
      ]),
    ],
    top: ROW * vertical.length,
  };
}
