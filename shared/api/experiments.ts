// 左の目次（口 experiments）と実験の見出し（口 experiment）の形。
import type { State } from '../spec.ts';

/** 実験の進み具合。置換できない組は済んだものとして数え、回す run が無ければ未着手。 */
export type Progress = '結果あり' | '計算中' | '途中' | '未着手';
/** run の置き場（runs/ の直下）の名前。目次も画面の URL もこの名前で run を分ける。 */
export type RunKind = 'parts' | 'models' | 'inputs' | 'bench';
/** 目次の実験 1 つ。description は何を回して何を見るかの一文、runs は置き場ごとの、実験の run の名前（宣言の順。parts は使うモデルの宣言の順。inputs は学習の系列が先）。 */
export type ExperimentEntry = {
  id: string;
  description: string;
  progress: Progress;
  rerun: Rerun;
  runs: Record<RunKind, string[]>;
};
/** 回し直しの目安。実験が使う run を置き場ごとに、回した数と全部の数（使わない置き場は total 0）と、回した run の計算にかかった秒の和。 */
export type Rerun = { seconds: number; places: Record<RunKind, { done: number; total: number }> };
/** 宣言の名前で引く run 1 本と、その状態。 */
export type NamedRun = { name: string; state: State };
/** 実験の目次。実験は宣言の順。running は回っている run の数、runs は完成した run の数（増えたら図を読み直す）。measures は比べ方の物差し。 */
export type Experiments = {
  experiments: ExperimentEntry[];
  running: number;
  runs: number;
  measures: { coincidenceWindow: number; gammaLine: number };
};

/** 実験 1 つ。並びは宣言の順。models はモデルごとに学習した入力（学習の系列。系列の一つ。学習しない KAM のモデルは null）と組んだ学習器の名前と、群ごとのゲート（状態の名前の並び）、pairs は入力 × モデルの評価、benches は GPU の実測。 */
export type ExperimentView = {
  id: string;
  description: string;
  declared: string;
  inputs: string[];
  models: { name: string; train: string | null; parts: string[]; groups: string[][] }[];
  parts: NamedRun[];
  pairs: { input: string; model: string; state: State }[];
  benches: NamedRun[];
};
