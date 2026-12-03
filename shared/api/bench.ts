// bench の画面（口 bench）の形：実験の GPU の実測の一覧（生のファイルの目録と、1 細胞あたりの VRAM）と、頼めばファイル 1 つの中身と ncu・cuobjdump の元の列。
import type { State } from './common.ts';

/** GPU の実測の頼み方。experiment は実験、open は中身を返すファイル（実測の名前と `<細胞の数>/<ファイルの名前>`）、
 * detail が true なら細胞の数ごとの行に、それを出した ncu.csv と cuobjdump.txt の計算に使う列も付ける。 */
export type BenchRequest = { experiment: string; open?: { bench: string; path: string }; detail?: boolean };
/** 実験の GPU の実測。宣言の順に、測った系列、モデル（null なら元のモデル）、run と、
 * 済んでいればツールの出力の目録（`<細胞の数>/<ファイルの名前>` と大きさ [B]。書かれていないものは無い）と、細胞の数ごとの ncu の実測値。
 * opened は頼んだファイル 1 つの中身（頼まなければ、または無ければ null）。 */
export type BenchReply = {
  benches: {
    name: string;
    input: string;
    model: string | null;
    run: { state: State; run: string };
    files: { path: string; bytes: number }[];
    summary: BenchSummary[];
  }[];
  opened: { bench: string; path: string; text: string } | null;
};
/** 細胞の数 1 つの、ncu が測った 1 ステップの VRAM への書き込み（区画ごとのカーネルの和）と、1 刻みのカーネルのコードの大きさ。storeBytes は VRAM へ書いた量（ステップをまたいで持つ変数の量にあたる）、
 * spillBytes はレジスタに収まらず VRAM へ逃げた量。codeBytes・constBytes は全カーネルの機械語（.text）と定数（.nv.constant2）の大きさの和で、細胞の数によらず全細胞で 1 つを共有する。
 * perCell は 1 細胞あたりの VRAM [B]：state は書き込み量を、kernel はコードと定数の和を、どちらも細胞の数で割ったもの（どれかが無ければ null）。
 * ncu・sections はそれを出した ncu.csv（Kernel Name・Metric Name・Metric Value）と cuobjdump.txt（Name・Size）の計算に使う列で、detail を頼んだときだけ（ほかは null）。 */
export type BenchSummary = {
  cells: number;
  storeBytes: number | null;
  spillBytes: number | null;
  codeBytes: number | null;
  constBytes: number | null;
  perCell: { state: number; kernel: number } | null;
  ncu: NcuRow[] | null;
  sections: SectionRow[] | null;
};
/** ncu.csv の 1 行の、計算に使う列。 */
export type NcuRow = { kernel: string; metric: string; value: number };
/** cuobjdump.txt のセクションの表の 1 行の、計算に使う列（Size は 16 進を数にしたもの）。 */
export type SectionRow = { name: string; bytes: number };
