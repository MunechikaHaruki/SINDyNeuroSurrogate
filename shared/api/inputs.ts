// inputs の画面（口 inputs）の形：入力 1 本の上の、元のモデルと各モデルの比べと、詳しく見るモデルの 1 組（縮約の系統ごと）。
import type { Line, Point, State, Window } from './common.ts';

/** 1 本の波形の発火。times は AP の山の時刻 [ms]、features は AP ごとの特徴量（eFEL。times と同じ順）。null は値が無い（nan）。 */
export type SpikeTrain = { times: number[]; features: Record<string, (number | null)[]> };
/** 1 点の Γ と、その式の各項（Kistler et al. 1997 の式 (4.1)）。matched は ±Δ 以内で一致した発火の数 N_coinc、bins は全体を幅 2Δ で割ったビンの数 K、
 * expected は偶然の一致の数 N_model N_original / K、normalization は 1 − N_original / K、value は Γ = (N_coinc − expected) / ((N_original + N_model) / 2) / normalization。 */
export type Coincidence = { value: number; matched: number; bins: number; expected: number; normalization: number };
/** 列 1 本のまとめ。rheobase は発火の始まり [原系, 置換系]（掃引しなければ null）。 */
export type ColumnSummary = { rheobase: [number | null, number | null] };

/** 入力（系列）1 つ。param と values は掃引するパラメータと値（単発なら null と空）、unit はそのパラメータの単位、points は掃引の点の見出し（単発なら「単発」）、
 * comps は区画の名前、stimulus は刺激が入る区間 [ms]、duration は系列の長さ [ms]。
 * spec は電流の宣言（掃引する前。表に出す）、original は点ごとの元のモデルの run（掃引の点の順。点 1 つが run 1 本）、trained はこの入力を学習データにしたモデル（学習の系列なら空でない）。 */
export type InputView = {
  name: string;
  param: string | null;
  unit: string;
  values: number[];
  points: string[];
  comps: string[];
  replaceTargets: string[];
  stimulus: Window;
  duration: number;
  dt: number;
  spec: { target: string; current_type: string; stim: string; current_params: Record<string, number> };
  original: { state: State; run: string }[];
  trained: string[];
};
/** 入力を 1 つのモデルで置き換えて、全部の点で回し終えた列。reduced は ExperimentView と同じ、runs は点ごとの run の id（掃引の点の順）。
 * criterion はモデルの群分けの Kepler 1992 の式(10)の左辺の、群をまたいだ最大（区画の型の静止状態で読む。仕方に依らない。小さいほど群を 1 本にまとめてよい。読めなければ null）。 */
export type ColumnView = {
  model: string;
  method: string;
  grouping: string;
  reduced: number;
  criterion: number | null;
  runs: string[];
};
/** 電位の線 1 本。model は列のモデルの名前で、原系は null。 */
export type VoltageLine = Line & { model: string | null };
/** 入力の頼み方。comp は比べる区画（省けば置き換えた区画のうち刺激する区画、無ければ最初に置き換える区画）、models は重ねるモデル（省けば回し終えた全部）、window は線の時間の範囲、waves が false なら線を返さない（指標だけを使う実験のページ）。
 * pair は 1 組（元のモデルと、回し終えたモデル model の列）の掃引の点 point での潜在空間、whole は元のモデルの掃引の点 point の区画 comps の全区画の図。 */
export type InputsRequest = {
  experiment: string;
  input: string;
  comp?: string;
  models?: string[];
  window?: Window;
  waves?: boolean;
  pair?: { model: string; point: number; zoom?: Window };
  whole?: { point: number; comps: string[] };
};
/** 1 組（学習した縮約）の潜在空間。latents と phases の原系は列の圧縮器で潜在へ写したもの（射影）。比べる区画を置き換えていなければ latents は空。置換系が発散した点では原系だけ。
 * 時系列（latents、slopes の lines と match、rebuilt）は範囲 zoom（既定は最初の発火の 5 ms 前から 50 ms）で返し、phases は全区間。phases は潜在ごとの (V, z) の相平面（キーは latents と同じ）。 */
export type LearnedPair = {
  family: 'learned';
  model: string;
  latents: Record<string, Line[]>;
  phases: Record<string, Line[]>;
  /** 原系の軌道の上の潜在の傾きの比べ（列の学習器の右辺と正解）。置き換えていない区画か、右辺を評価しない形（form=sindy）なら null。error は掃引の点の全区間。 */
  slopes: SlopeCompare | null;
  /** この入力の上での圧縮：列の学習器ごとの群のゲートの、元のモデルの時系列と、それを列の圧縮器で写した z から decoder で作り直した時系列。
   * order は区画の型の状態の並び（ゲートの色をほかのページと揃える）。置き換えていない区画では空。 */
  rebuilt: GateRebuild[];
  /** 時系列の範囲。 */
  zoom: Window;
  order: string[];
  /** 同じ入力の上の、群のゲートごとの再構成誤差（掃引の点 point の全区間。原系のゲートと、射影した z から作り直したゲートの差の RMSE と、ゲートの振れ幅）。学習の系列の入力では学習データの上の値。 */
  errors: { gate: string; rmse: number | null; range: number }[];
};
/** 1 組（KAM）の等価電位（Kepler 1992 の図 2 の形）。時系列はどれも範囲 zoom で、単位は mV。voltage は元のモデルの膜電位、
 * groups は列の学習器（群）ごとに、群のゲートの元のモデルの等価電位 v_i = x̄_i⁻¹(x_i)、式(10)の左辺（静止状態で読む）、置換系を回した ψ（発散した点では null）。
 * phase と psiPhase は同じものを時刻を消して (V, 電位) の平面に置いた全区間の軌道（原典の図 4 の形。x が膜電位、y が等価電位か ψ）。
 * order は区画の型の状態の並び（ゲートの色をほかのページと揃える）。置き換えていない区画では groups は空。 */
export type KamPair = {
  family: 'kam';
  model: string;
  zoom: Window;
  order: string[];
  voltage: Point[];
  groups: {
    latent: string;
    criterion: number;
    gates: { gate: string; potential: Point[]; phase: Point[] }[];
    psi: Point[] | null;
    psiPhase: Point[] | null;
  }[];
};
/** 1 組。モデルの縮約の系統（学習した縮約か KAM か）で中身が分かれ、描く部品も系統ごとに分かれる。 */
export type PairCompare = LearnedPair | KamPair;
/** 元のモデルの、区画ごとの膜電位・内部電流・ゲート（0〜1 の状態）・ゲートでない状態（Traub の Ca 濃度 XI など）。 */
export type WholeWaves = { voltage: Line[]; internal: Line[]; gates: Line[]; states: Line[] };
/** 入力の答え。points は掃引の点ごとの注入電流と、原系と発散していない列の電位（縦軸を揃えられるよう全点）と、発散した列と、原系が発散したか（lost。その点は比べない）。
 * キーはどれもモデルの名前。summaries は列ごとのまとめ、spikes は掃引の点ごとの発火（原系と列）、pair と whole は頼んだときだけの 1 組と全区画の図。 */
export type InputsReply = {
  input: InputView;
  comp: string;
  columns: ColumnView[];
  points: { current: Point[]; voltages: VoltageLine[]; diverged: string[]; lost: boolean }[];
  summaries: Record<string, ColumnSummary>;
  spikes: { original: SpikeTrain[]; columns: Record<string, SpikeTrain[]> };
  pair: PairCompare | null;
  whole: WholeWaves | null;
  /** 列ごと（キーはモデルの名前）・掃引の点ごとの、選んだ区画の発火の比べ。count は 0 mV を上向きに横切った数（原系・列）、gamma は Γ とその式の各項（どちらも発火しないか、原系か列が発散した点では null）、peak は山（0 mV を越えた発火の最大値）の平均の差 [mV]（置換系 − 原系）、lastShift は両方にある最後の山の時刻のずれの大きさ [ms]（決まらなければ null）、diverged は列が発散したか。 */
  crossings: Record<
    string,
    {
      count: [number, number];
      gamma: Coincidence | null;
      peak: number | null;
      lastShift: number | null;
      diverged: boolean;
    }[]
  >;
};
/** 区画 comp のゲート gate の、元の時系列と、潜在から decoder で作り直した時系列（作り直せなければ空）。 */
export type GateRebuild = { gate: string; comp: string; original: Point[]; rebuilt: Point[] };
/** 元のモデルの軌道の上の、潜在の傾きの比べ。正解は軌道を潜在へ写した z(t) の前進差分、学習器はその時刻の潜在と状態に右辺が返す dz/dt。
 * lines は潜在ごとの時系列（正解・学習器）、match は潜在ごとの正解 × 学習器の散布（対角に乗れば一致）、error は潜在ごとの全区間の
 * 差の RMSE と正解の標準偏差（RMSE ÷ 標準偏差が、傾きの動きに対するずれの大きさ）。区画が 2 つ以上なら名前に区画を添える。 */
export type SlopeCompare = {
  lines: Record<string, Line[]>;
  match: Line[];
  error: { latent: string; rmse: number; scale: number }[];
};
