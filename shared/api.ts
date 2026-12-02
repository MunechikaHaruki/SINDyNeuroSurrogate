// 帰りの JSON の形。計算する機械の API（remote/serve.ts）の口ごとの受け取りと返事で、手元（ビューアとエージェント用の CLI）はこの型だけを import して POST /<口> に JSON を送る。
// 口は実験の目次と実験 1 つ、run の置き場（runs/ の inputs・models・parts・bench）ごとの 1 つ、run の一覧、仕事を起こす口。
// 計算する機械が run の保存の形を知り、指標の計算も線の間引きも答えの組み立ても済ませて、すぐ描ける形で返す。手元は run のパスも列の位置も知らず、描くことと選ぶことだけを持つ。
// 波形は回線に出さない。返すのは間引いた線・軌跡・分布・指標・表の値だけ。
import type { BenchRow } from './runs.ts';
import type { State } from './spec.ts';

export type { BenchRow } from './runs.ts';
export type { State } from './spec.ts';

/** 線の 1 点。 */
export type Point = { x: number; y: number };
/** 線 1 本。 */
export type Line = { label: string; points: Point[] };
/** 時間の範囲 [ms]。省けば系列の全体。 */
export type Window = [number, number];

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

/** 実験 1 つ。並びは宣言の順。models はモデルごとに学習した入力（学習の系列。inputs の一つ。学習しない KAM のモデルは null）と組んだ学習器の名前、pairs は入力 × モデルの評価、benches は GPU の実測。 */
export type ExperimentView = {
  id: string;
  description: string;
  declared: string;
  inputs: string[];
  models: { name: string; train: string | null; parts: string[] }[];
  parts: NamedRun[];
  pairs: { input: string; model: string; state: State }[];
  benches: NamedRun[];
};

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
 * groups は列の学習器（群）ごとに、群のゲートの元のモデルの等価電位 v_i = x̄_i⁻¹(x_i) と式(6)の重み α_i、式(10)の左辺、置換系を回した ψ（発散した点では null）。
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
    gates: { gate: string; weight: number; potential: Point[] }[];
    psi: Point[] | null;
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

/** モデルのページの頼み方。model は宣言の名前（実験の models の一覧）。 */
export type ModelsRequest = { experiment: string; model: string };
/** 組んだ 1 刻みの演算の回数の 1 行。op は演算（exp・div・pm・mul）、diff は置換系 − 元のモデル。 */
export type CostRow = { op: string; surrogate: number; original: number; diff: number };
/** モデル 1 本（モデルの run）。cell・form・absorbed は組み立て、parts は組んだ学習器の名前（群の順）、cost は組んだ 1 刻みの演算の回数（まだ回していなければ null）。 */
export type ModelsReply = {
  model: string;
  run: { state: State; run: string };
  cell: string;
  form: string;
  absorbed: string[];
  parts: string[];
  cost: CostRow[] | null;
};

/** 学習器の頼み方。part は宣言の名前（実験の parts の一覧）、comps はゲートの空間に学習データの軌道を描く区画（省けば学習した最初の区画）、window はその時間の範囲（省けば全体）。 */
export type PartsRequest = { experiment: string; part: string; comps?: string[]; window?: Window };
/** 区画 comp のゲート gate の、元の時系列と、潜在から decoder で作り直した時系列（作り直せなければ空）。 */
export type GateRebuild = { gate: string; comp: string; original: Point[]; rebuilt: Point[] };
/** SINDy の右辺の 1 本（対象 target の時間微分）。項をレートの因子 rate（α_n(V) や (α_n + β_n)(V)。無ければ空）ごとにまとめ、
 * 因子ごとに残りの単項 monomial（1、z_{1}、V など）と係数 xi を項ライブラリの順に並べる。どれも sympy の LaTeX のまま。 */
export type SindyEquation = {
  target: string;
  groups: { rate: string; terms: { monomial: string; xi: number }[] }[];
};
/** 元のモデルの軌道の上の、潜在の傾きの比べ。正解は軌道を潜在へ写した z(t) の前進差分、学習器はその時刻の潜在と状態に右辺が返す dz/dt。
 * lines は潜在ごとの時系列（正解・学習器）、match は潜在ごとの正解 × 学習器の散布（対角に乗れば一致）、error は潜在ごとの全区間の
 * 差の RMSE と正解の標準偏差（RMSE ÷ 標準偏差が、傾きの動きに対するずれの大きさ）。区画が 2 つ以上なら名前に区画を添える。 */
export type SlopeCompare = {
  lines: Record<string, Line[]>;
  match: Line[];
  error: { latent: string; rmse: number; scale: number }[];
};
/** 圧縮器に固有の中身（compressor/own.json）。PCA は寄与率（捨てた成分も）と保持した数と、保持した成分の寄与率の和 explained と、主成分の向き components（保持した成分 × 群のゲート）と平均 mean（群のゲートごと）、AE は隠れ層の幅。 */
export type CompressorOwn =
  | { kind: 'pca'; ratios: number[]; kept: number; explained: number; components: number[][]; mean: number[] }
  | { kind: 'ae'; hidden: number }
  | { kind: 'kam'; weights: number[]; criterion: number };
/** 右辺に固有の中身（rhs/own.json）。SINDy は項ライブラリ、ほかの設定、0 でない係数の数と全係数の数、対象ごとの式。UDE は層の形と学習の損失。 */
export type RhsOwn =
  | { kind: 'sindy'; library: string[]; settings: string[]; nnz: number; size: number; equations: SindyEquation[] }
  | { kind: 'ude'; layers: number[][]; losses: Record<string, number | null> }
  | { kind: 'kam' };
/** 学習器の右辺を関数として見るもの（rhs/field.json）。V は膜電位の格子 [mV]、latents は潜在ごとに、z の格子と、学習器の右辺 learned と元のモデルの潜在の速さ original の
 * (V, z) の格子（z の行 × V の列、有限でなければ null。元のモデルは群のゲートを decoder の曲線の上に置き、元のゲートの式で動かしたもの）。潜在が 2 本以上ならほかの潜在を学習データの平均に置いた断面。
 * gates は群のゲートごとに、膜電位を V に固定したときの元のゲートとの比べ（GateField）。仕方によらず元のゲートの言葉で読めるように、潜在が 1 本の学習器だけが持つ（2 本以上は null）。 */
export type RhsField = {
  V: number[];
  latents: { latent: string; z: number[]; learned: (number | null)[][]; original: (number | null)[][] }[];
  gates: GateField[] | null;
};
/** 群のゲート 1 本の、膜電位を V に固定したときの比べ。steady は元のゲートの定常値 x̄(V) と、学習器の z が落ち着く先 z∞(V)（右辺が正から負へ 0 を横切る所）を
 * decoder でゲートに戻した値、tau は元のゲートの時定数 τ(V) = 1/(α + β) と、学習器の z がそこへ戻る時定数 −1/(∂f/∂z)（潜在が 1 本なので、戻したどのゲートもこの速さで戻る）[ms]。 */
export type GateField = { gate: string; steady: Line[]; tau: Line[] };
/** 群のゲートの空間（座標は gates の順）。圧縮器がゲートの動きをどの軸へ潰すかを見る。
 * axes は潜在の軸ごとの圧縮の軸：decode の曲線（ほかの軸は学習データの平均）をゲートの空間の点の並びにしたもの（z はその点の潜在の値、z の増える順）。
 * data は学習データの軌道を描いた区画ごとに、時間の範囲で間引いた点。
 * levels は encoder の等高線の格子で、群のゲート 2 本（位置 x < y、gates の順）ずつ、格子 xs × ys の上の潜在ごとの値（ys の行 × xs の列、有限でなければ null）。
 * encoder が非線形な AE だけが持ち、PCA は空（等高線は軸に垂直な直線になる）。 */
export type GateSpace = {
  axes: { latent: string; points: number[][]; z: number[] }[];
  data: { label: string; points: number[][] }[];
  levels: {
    x: number;
    y: number;
    xs: number[];
    ys: number[];
    latents: { latent: string; values: (number | null)[][] }[];
  }[];
};
/** 学習器 1 本。欄は学習器の run の置き場に 1 つずつ対応する：組み立て（spec.json）の label・setup・latents・gates、ゲートの空間（compressor/decode.json と学習データ）、
 * 圧縮器に固有の中身（compressor/own.json）、右辺に固有の中身（rhs/own.json）、右辺の格子（rhs/field.json）。学習データの上の作り直しと z は、学習の系列 train の入力のページが見せる。
 * label は群の名前（h+n）、setup は組み立ての表、gates は群のゲート、train は学習した入力（学習の系列の名前。学習しない KAM は null）、gateOrder は区画の型の状態の並び（ゲートの色をほかのページと揃えるのに使う）、space は群のゲートの空間の軌道と圧縮の軸、field は右辺を関数として見るもの（膜電位も同定する形は null）。
 * trail はゲートの空間に描いた学習データの軌道の、学習した区画 comps と描いた区画 shown、学習データの長さ duration [ms] と描いた時間の範囲 window（学習データを持たない KAM は null で、space.data も空）。
 * training は学習データの中身（学習しない KAM は null）、dataset はそのうち学習に使った列の時系列、io は圧縮器と右辺が学習で何を受けて何を返すか。 */
export type PartsReply = {
  run: string;
  label: string;
  setup: { label: string; value: string }[];
  latents: string[];
  gates: string[];
  train: string | null;
  gateOrder: string[];
  space: GateSpace;
  compressor: CompressorOwn;
  rhs: RhsOwn;
  field: RhsField | null;
  trail: { comps: string[]; shown: string[]; duration: number; window: Window } | null;
  training: Training | null;
  dataset: TrainingSet | null;
  io: LearnerIo;
};

/** 学習に実際に使った列の時系列。描く区画（trail.shown）と時間の範囲（trail.window）の、内部電流 I_internal（注入した区画では注入電流も含む）・膜電位 V・群のゲート。学習データを持たない KAM は null。 */
export type TrainingSet = { current: Line[]; voltage: Line[]; gates: Line[] };

/** 学習データ。学習の入力の元のモデルの run（inputs/<鍵>/original）で、元のモデル target を電流 current（値 params、刺激する区画 stim）で
 * 長さ duration [ms]・刻み dt [ms] だけ回したもの。comps は学習に使った区画（run の書き出しから）、chosen は学習を 1 区画へ絞ったか（false は型が同じ全区画）。 */
export type Training = {
  run: string;
  target: string;
  current: string;
  params: string[];
  stim: string;
  dt: number;
  duration: number;
  comps: string[];
  chosen: boolean;
};

/** 学習器の入出力の列の名前。圧縮器は群のゲート from を潜在 to へ写す。右辺は状態 state と外から与える given を受け、target（状態の時間微分）を当てる。 */
export type LearnerIo = {
  compressor: { from: string[]; to: string[] };
  rhs: { state: string[]; given: string[]; target: string[] };
};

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

/** 口ごとの受け取りと返事。 */
export type Api = {
  /** 実験の目次（実験群 → 実験と、その run の名前）と、回っている数。 */
  experiments: { body: Record<string, never>; reply: Experiments };
  /** 実験 1 つの設定と、回す組の状態。 */
  experiment: { body: { experiment: string }; reply: ExperimentView };
  /** 入力 1 つを、回し終えたモデルの列と比べたもの（頼めば 1 組の潜在空間と全区画の図も）。 */
  inputs: { body: InputsRequest; reply: InputsReply };
  /** モデル 1 本の組み立てと演算の回数。 */
  models: { body: ModelsRequest; reply: ModelsReply };
  /** 学習器 1 本。 */
  parts: { body: PartsRequest; reply: PartsReply };
  /** GPU の実測 1 本。 */
  bench: { body: BenchRequest; reply: BenchReply };
};
