// bench の画面（口 bench）の形：実験の GPU の実測の一覧。
import type { State } from './common.ts';

/** GPU の実測の頼み方：実験。 */
export type BenchRequest = { experiment: string };
/** 実験の GPU の実測。宣言の順に、測った系列、モデル（null なら元のモデル）、run と、
 * 済んでいればツールの出力そのもの（`<細胞の数>/<ファイルの名前>` → 中身。書かれていないものは無い）。 */
export type BenchReply = {
  benches: { name: string; input: string; model: string | null; run: { state: State; run: string }; files: Record<string, string> }[];
};
