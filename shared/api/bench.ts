// bench の画面（口 bench）の形：GPU の実測 1 本。
import type { BenchRow } from '../runs.ts';
import type { State } from './common.ts';

export type { BenchRow } from '../runs.ts';

/** GPU の実測の頼み方。files ならツールの出力のファイルそのものも返す。 */
export type BenchRequest = { experiment: string; bench: string; files?: boolean };
/** GPU の実測 1 本。model が null なら元のモデル、dt は入力の刻み [ms]、rows は細胞の数ごとの行（計算する機械がツールの出力から集める）。
 * files は細胞の数 → ファイルの名前 → 中身（無ければ null）、tools はファイルの名前 → それを書いたツール。 */
export type BenchReply = {
  name: string;
  input: string;
  model: string | null;
  cells: number[];
  ncu: boolean;
  dt: number;
  run: { state: State; run: string };
  machine: { device: string; host: string; created: string } | null;
  rows: BenchRow[];
  files?: Record<number, Record<string, string | null>>;
  tools: Record<string, string>;
};
