// GPU の実測の図の計算。測った細胞の数ごとに、1 細胞あたりの VRAM を、細胞ごとに持つ量（1 刻みに書く量）と、全細胞で 1 つを共有する量（カーネルのコードと定数）を細胞の数で割った分に分ける。
import type { BenchSummary } from '../../../shared/api/bench.ts';

/** 棒の 1 段。cells は測った細胞の数、model はモデルの名前、part は内訳の名前、bytes は 1 細胞あたりの量 [B]。 */
export type Bar = { cells: number; model: string; part: string; bytes: number };

/** 内訳の名前。 */
export const STATE = '持ち越す状態';
export const KERNEL = 'カーネルのコードと定数';

/** 1 モデルの測った行を棒の段にする。持ち越す状態は書き込み量を、カーネルはコードと定数の和を、どちらも細胞の数で割る。どれかが無い行は飛ばす。 */
export function barsOf(model: string, rows: BenchSummary[]): Bar[] {
  const bars: Bar[] = [];
  for (const row of rows) {
    if (row.storeBytes === null || row.codeBytes === null || row.constBytes === null) continue;
    const state = row.storeBytes / row.cells;
    const kernel = (row.codeBytes + row.constBytes) / row.cells;
    bars.push({ cells: row.cells, model, part: STATE, bytes: state });
    bars.push({ cells: row.cells, model, part: KERNEL, bytes: kernel });
  }
  return bars;
}
