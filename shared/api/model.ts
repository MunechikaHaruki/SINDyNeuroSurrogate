// model の画面（口 model）の形：モデル 1 本の組み立てと演算の回数と、その学習器 1 本の中身。
import type { Line, State, Window } from './common.ts';

/** model の画面の頼み方。model は宣言の名前（実験の models の一覧）、part は見る学習器（宣言の名前。省けばモデルの最初の学習器）、
 * comps はゲートの空間に学習データの軌道を描く区画（省けば学習した最初の区画）、window はその時間の範囲（省けば全体）。 */
export type ModelRequest = { experiment: string; model: string; part?: string; comps?: string[]; window?: Window };
/** model の画面の答え。model はモデルの run の組み立てと演算の回数、learner は見る学習器の中身（その学習器の run をまだ回していなければ null）。 */
export type ModelReply = { model: ModelView; learner: Learner | null };
/** 組んだ 1 刻みの演算の回数の 1 行。op は演算（exp・div・pm・mul）、diff は置換系 − 元のモデル。 */
export type CostRow = { op: string; surrogate: number; original: number; diff: number };
/** モデル 1 本（モデルの run）。cell・form・absorbed は組み立て、parts は組んだ学習器の名前（群の順）、cost は組んだ 1 刻みの演算の回数（まだ回していなければ null）。 */
export type ModelView = {
  model: string;
  run: { state: State; run: string };
  cell: string;
  form: string;
  absorbed: string[];
  parts: string[];
  cost: CostRow[] | null;
};

/** SINDy の右辺の 1 本（対象 target の時間微分）。項をレートの因子 rate（α_n(V) や (α_n + β_n)(V)。無ければ空）ごとにまとめ、
 * 因子ごとに残りの単項 monomial（1、z_{1}、V など）と係数 xi を項ライブラリの順に並べる。どれも sympy の LaTeX のまま。 */
export type SindyEquation = {
  target: string;
  groups: { rate: string; terms: { monomial: string; xi: number }[] }[];
};
/** 圧縮器に固有の中身（compressor/own.json）。PCA は寄与率（捨てた成分も）と保持した数と、保持した成分の寄与率の和 explained と、主成分の向き components（保持した成分 × 群のゲート）と平均 mean（群のゲートごと）、AE は隠れ層の幅、KAM は Kepler 1992 の式(10)の左辺（区画の型の静止状態で読む）。 */
export type CompressorOwn =
  | { kind: 'pca'; ratios: number[]; kept: number; explained: number; components: number[][]; mean: number[] }
  | { kind: 'ae'; hidden: number }
  | { kind: 'kam'; criterion: number };
/** 右辺に固有の中身（rhs/own.json）。SINDy は項ライブラリ、ほかの設定、0 でない係数の数と全係数の数、対象ごとの式。閉包（Galerkin + 補正）は SINDy と同じ形で補正の係数を持ち、losses に Galerkin だけと補正後の窓の損失。Galerkin と閉包の projection は、射影を膜電位への効きで重み付けたもの（無ければ PCA の向き）。閉包の base は土台の項で、kam なら KAM の右辺（無ければ Galerkin の項）。anchor は補正に (ψ − V) を掛けたもの。UDE は層の形と学習の損失。 */
export type RhsOwn =
  | { kind: 'sindy'; library: string[]; settings: string[]; nnz: number; size: number; equations: SindyEquation[] }
  | { kind: 'ude'; layers: number[][]; losses: Record<string, number | null> }
  | { kind: 'galerkin'; projection?: 'current' }
  | { kind: 'closure'; library: string[]; settings: string[]; nnz: number; size: number; equations: SindyEquation[]; losses: Record<string, number | null>; projection?: 'current'; base?: 'kam'; anchor?: true }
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
export type Learner = {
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

/** 学習に実際に使った列の時系列。描く区画（trail.shown）と時間の範囲（trail.window）の、内部電流 I_internal（注入した区画では注入電流も含む）・膜電位 V・群のゲート。学習データを持たない KAM は null。
 * PCA の学習器だけが、圧縮の後の rebuilt（z から decoder で戻した群のゲート）と、右辺の教師 latent（ゲートを encoder で写した潜在 z）と slope（z を pysindy の既定の差分で微分した dz/dt）を持つ（ほかは空）。 */
export type TrainingSet = { current: Line[]; voltage: Line[]; gates: Line[]; rebuilt: Line[]; latent: Line[]; slope: Line[] };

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
