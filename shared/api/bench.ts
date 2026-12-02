// bench の画面（口 bench）の形：実験の GPU の実測の一覧。
import type { State } from './common.ts';

/** GPU の実測の頼み方：実験。 */
export type BenchRequest = { experiment: string };
/** 実験の GPU の実測。宣言の順に、測った系列、モデル（null なら元のモデル）、run と、
 * 済んでいればツールの出力そのもの（`<細胞の数>/<ファイルの名前>` → 中身。書かれていないものは無い）と、細胞の数ごとの ncu の実測値。 */
export type BenchReply = {
  benches: {
    name: string;
    input: string;
    model: string | null;
    run: { state: State; run: string };
    files: Record<string, string>;
    summary: BenchSummary[];
  }[];
};
/** 細胞の数 1 つの、ncu が測った 1 ステップの VRAM への書き込み（区画ごとのカーネルの和）と、1 刻みのカーネルのコードの大きさ。storeBytes は VRAM へ書いた量（ステップをまたいで持つ変数の量にあたる）、
 * spillBytes はレジスタに収まらず VRAM へ逃げた量。ncu はそれを出した ncu.csv の、計算に使う列（Kernel Name・Metric Name・Metric Value）だけを抜き出した全行。ncu で測っていなければどれも null。
 * codeBytes・constBytes は全カーネルの機械語（.text）と定数（.nv.constant2）の大きさの和で、細胞の数によらず全細胞で 1 つを共有する。sections はそれを出した cuobjdump.txt の、計算に使う列（Name・Size）だけ。無ければ null。 */
export type BenchSummary = {
  cells: number;
  storeBytes: number | null;
  spillBytes: number | null;
  ncu: NcuRow[] | null;
  codeBytes: number | null;
  constBytes: number | null;
  sections: SectionRow[] | null;
};
/** ncu.csv の 1 行の、計算に使う列。 */
export type NcuRow = { kernel: string; metric: string; value: number };
/** cuobjdump.txt のセクションの表の 1 行の、計算に使う列（Size は 16 進を数にしたもの）。 */
export type SectionRow = { name: string; bytes: number };
