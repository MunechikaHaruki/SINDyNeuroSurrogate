// 比べのカード（口 compare）の形：実験の全部の系列の、掃引の点 × モデルの Γ の表。選んでいる系列に依らず、どのタブの上にも同じ表を出す。

/** 頼み方。comp は比べる区画（省けば系列ごとの既定：置き換えた区画のうち刺激する区画、無ければ最初に置き換える区画）。 */
export type CompareRequest = { experiment: string; comp?: string };
/** 行になるモデル（どれかの系列を全部の点で回し終えたもの）。reduced はまとめて減らした状態の数（群ごとのゲートの数 − 潜在の本数の和と、膜電位へ吸収したゲートの数）。 */
export type CompareModel = { model: string; method: string; grouping: string; reduced: number };
/** マス 1 つ。gamma は Γ（どちらも発火しないか、元のモデルか置換系が発散した点では null）、diverged は置換系が発散したか。 */
export type CompareCell = { gamma: number | null; diverged: boolean };
/** 系列 1 つ。comp は比べた区画（頼まれた区画を持たなければ null で、cells は空）、param・unit・values・points は掃引の見出し（InputView と同じ）、
 * cells はモデルの名前 → 掃引の点ごとのマス（この系列を回し終えていないモデルは無い）。 */
export type CompareSeries = {
  input: string;
  comp: string | null;
  param: string | null;
  unit: string;
  values: number[];
  points: string[];
  cells: Record<string, CompareCell[]>;
};
/** 比べの答え。comps は選べる区画（全部の系列の区画を重ねずに並べたもの）。models と series は宣言の順で、元のモデルをまだ回していない系列は無い。 */
export type CompareReply = { comps: string[]; models: CompareModel[]; series: CompareSeries[] };
