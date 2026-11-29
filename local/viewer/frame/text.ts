// 表と図に出す文字の書き方。HTML として安全にすること、数値の書き方。

/** 表に入れる文字を HTML として安全にする。 */
export function esc(text: string | number): string {
  return String(text).replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`);
}

/** 学習側の値の書き方。整数はそのまま、桁の大きいか小さい値は指数、ほかは小数 3 桁。 */
export function summaryValue(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—';
  if (Number.isInteger(value)) return String(value);
  return Math.abs(value) >= 1000 || (value !== 0 && Math.abs(value) < 0.01) ? value.toExponential(2) : value.toFixed(3);
}
