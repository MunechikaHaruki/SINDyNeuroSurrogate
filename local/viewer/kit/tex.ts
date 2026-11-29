// 数式を KaTeX で組む。図は {@html tex`\mu_k`}（本文中）と {@html eq`...`}（独立した式）で使う。
// タグ付きテンプレートは String.raw と同じくバックスラッシュをそのまま渡すので、TeX をエスケープせずに書ける。
import katex from 'katex';
import 'katex/dist/katex.min.css';

const render =
  (displayMode: boolean) =>
  (strings: TemplateStringsArray, ...values: unknown[]): string =>
    katex.renderToString(String.raw(strings, ...values), { displayMode, throwOnError: false, output: 'html' });

/** 文字列の TeX を組む。display なら独立した式。 */
export function math(source: string, display = false): string {
  return katex.renderToString(source, { displayMode: display, throwOnError: false, output: 'html' });
}

/** 本文中の数式 */
export const tex = render(false);

/** 独立した式（中央揃え、前後に余白） */
export const eq = render(true);

/** 題のような短い文。`$…$` の中だけを本文中の数式として組み、ほかは文字のまま出す。 */
export function texText(text: string): string {
  return text
    .split(/(\$[^$]+\$)/)
    .map(part =>
      part.startsWith('$') && part.endsWith('$') && part.length > 1
        ? katex.renderToString(part.slice(1, -1), { throwOnError: false, output: 'html' })
        : part.replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`),
    )
    .join('');
}
