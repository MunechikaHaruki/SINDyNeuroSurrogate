// 計算する機械の API（remote/serve.ts）の口の一覧。口は見せる画面ごとに 1 つで、形は画面ごとのファイル（./api/<画面>.ts）が持つ：
// 左の目次と実験の見出し（experiments・experiment）、全部のタブの上の比べ（compare）、タブの inputs、model、bench。手元（ビューアとエージェント用の CLI）は自分の画面のファイルの型だけを import して POST /<口> に JSON を送る。
// 計算する機械が run の保存の形を知り、どの run を読んで組むかも、指標の計算も線の間引きも済ませて、すぐ描ける形で返す。手元は run のパスも列の位置も知らず、描くことと選ぶことだけを持つ。
// 波形は回線に出さない。返すのは間引いた線・軌跡・分布・指標・表の値だけ。
import type { BenchReply, BenchRequest } from './api/bench.ts';
import type { CompareReply, CompareRequest } from './api/compare.ts';
import type { Experiments, ExperimentView } from './api/experiments.ts';
import type { InputsReply, InputsRequest } from './api/inputs.ts';
import type { ModelReply, ModelRequest } from './api/model.ts';
import type { TalkReply, TalkRequest } from './api/talk.ts';

/** 口ごとの受け取りと返事。 */
export type Api = {
  /** 左の目次。実験の目次（実験群 → 実験と、その run の名前）と、回っている数。 */
  experiments: { body: Record<string, never>; reply: Experiments };
  /** 実験 1 つの設定と、回す組の状態。 */
  experiment: { body: { experiment: string }; reply: ExperimentView };
  /** 実験の全部の系列の、掃引の点 × モデルの Γ の表。 */
  compare: { body: CompareRequest; reply: CompareReply };
  /** 入力 1 つを、回し終えたモデルの列と比べたもの（頼めば 1 組の潜在空間と全区画の図も）。 */
  inputs: { body: InputsRequest; reply: InputsReply };
  /** モデル 1 本の組み立てと演算の回数と、その学習器 1 本。 */
  model: { body: ModelRequest; reply: ModelReply };
  /** GPU の実測 1 本。 */
  bench: { body: BenchRequest; reply: BenchReply };
  /** 発表の中継。Mac の発表と iPad の発表者の画面の間で、今のスライドと「次へ・前へ」を渡す（runs は読まない）。 */
  talk: { body: TalkRequest; reply: TalkReply };
};
