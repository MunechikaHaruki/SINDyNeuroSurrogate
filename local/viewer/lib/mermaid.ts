// Mermaid で書いた図（依存関係、クラス図、流れ）。配置は Mermaid が決めるので、頻繁に書き換える図に向く。
//
//   <figure aria-label="層の依存" {@attach mermaid(`flowchart LR
//     core --> neurons --> sim
//   `)}></figure>
//
// 書き間違いは図の代わりに Mermaid のエラーをそのまま出す。図の置き方（中央寄せ、幅に収まらない分は横に送る）もここが付ける。Mermaid は大きいので、図を開いたときだけ読み込む。
import type { Attachment } from 'svelte/attachments';
import { PALETTE } from './palette.ts';

/** ページに複数置いても描画先がぶつからないように、図ごとに id を変える。 */
let count = 0;

/** 要素に Mermaid の図を描く。code が変わると描き直す。 */
export function mermaid(code: string): Attachment<HTMLElement> {
  return node => {
    node.classList.add('my-6', 'flex', 'justify-center', 'overflow-x-auto');
    let alive = true;
    void (async () => {
      const { default: mermaid } = await import('mermaid');
      mermaid.initialize({
        startOnLoad: false,
        theme: 'base',
        themeVariables: {
          fontFamily: 'inherit',
          primaryColor: 'white',
          primaryBorderColor: PALETTE.green,
          primaryTextColor: PALETTE.ink,
          lineColor: PALETTE.ink,
        },
      });
      try {
        const { svg } = await mermaid.render(`mermaid-${++count}`, code);
        if (alive) node.innerHTML = svg;
      } catch (e) {
        if (!alive) return;
        const error = document.createElement('pre');
        error.className = 'text-sm text-rust';
        error.textContent = e instanceof Error ? e.message : String(e);
        node.replaceChildren(error);
      }
    })();
    return () => {
      alive = false;
    };
  };
}
