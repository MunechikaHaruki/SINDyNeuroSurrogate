// 行列を、値を書いた表の HTML にする。report は {@html matrixTable({ rows, columns, values })} で置く。
//
//   {@html matrixTable({ rows: features.map(f => tex`${f}`), columns: targets.map(t => tex`${t}`), values: matrix })}
//
// rows と columns は見出しの HTML（KaTeX の出力など）、values[i][j] が i 行 j 列。0 のセルは「·」と書く。
// セルの地の色が値の符号と大きさを表す（負 rust、正 green、0 は無地）。色の濃さは log(1 + |値|) を最大の値で割った割合で、
// 桁の違う係数が並んでも小さい値の符号が読める。表の見た目（幅に収まらない分は横に送り、数字の幅を揃えて右に寄せ、見出しの行は左寄せ）もここが書く。
import { PALETTE } from './palette.ts';

/** セルの地の色。白から符号の色へ、log(1 + |値|) が最大の値 largest に対して占める割合だけ寄せる。 */
export function cellColor(value: number, largest: number): string {
  if (value === 0) return 'transparent';
  const share = Math.log1p(Math.abs(value)) / Math.log1p(largest);
  const target = value < 0 ? PALETTE.rust : PALETTE.green;
  return `color-mix(in srgb, ${target} ${Math.round(share * 70)}%, white)`;
}

/** セルの値。0 は「·」、桁の大きいか小さい値は指数表記、ほかは有効 3 桁。 */
export function cellText(value: number): string {
  if (value === 0) return '·';
  const size = Math.abs(value);
  return size >= 1000 || size < 0.01 ? value.toExponential(1) : value.toPrecision(3);
}

/** 行列の表の HTML。 */
export function matrixTable({
  rows,
  columns,
  values,
}: {
  rows: readonly string[];
  columns: readonly string[];
  values: readonly (readonly number[])[];
}): string {
  let largest = 0;
  for (const row of values) for (const value of row) largest = Math.max(largest, Math.abs(value));
  if (largest === 0) largest = 1;
  const head = `<tr><th></th>${columns.map(c => `<th>${c}</th>`).join('')}</tr>`;
  const body = rows
    .map(
      (row, i) =>
        `<tr><th class="text-left font-normal">${row}</th>${(values[i] ?? []).map(v => `<td class="text-right" style="background-color: ${cellColor(v, largest)}">${cellText(v)}</td>`).join('')}</tr>`,
    )
    .join('');
  return `<div class="overflow-x-auto"><table class="tabular-nums"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}
