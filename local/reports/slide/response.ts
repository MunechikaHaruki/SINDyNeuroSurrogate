// スライドの「ニューロン数理モデル」の図の計算。Traub の単一区画（11 状態）に定常電流を入れ、膜電位・ゲート・Ca 濃度 χ の時系列を返す。
// 右辺と初期状態は prior-work の traub.ts（研究コードの traub.json から読む）をそのまま使う。
import { Solver } from 'odex';
import { fullDerivative, gateNames, initial, readFull, type GateName } from '../materials/prior-work/traub.ts';

/** 定常電流。start から width [ms] だけ amplitude [µA/cm²] を流す。 */
export const STEP_CURRENT = { start: 10, width: 80, amplitude: 5 };
/** 描く長さと標本の間隔 [ms]。 */
export const LENGTH = 100;
const STEP = 0.05;
/** 入力の前に落ち着かせる長さ [ms]。 */
const WARMUP = 200;

/** 描くゲート。電位で動く 8 つと、Ca で開く AHP のゲート q。 */
export const GATES = [...gateNames, 'q'] as const;
export type Gate = GateName | 'q';
/** 1 時刻の状態。v は膜電位 [mV]、gates はゲートの開き具合、chi は Ca 濃度に比例する量。 */
export type ResponseSample = { time: number; v: number; gates: Record<Gate, number>; chi: number };

/** 時刻 t の電流 [µA/cm²]。 */
export function current(t: number): number {
  const on = t >= STEP_CURRENT.start && t < STEP_CURRENT.start + STEP_CURRENT.width;
  return on ? STEP_CURRENT.amplitude : 0;
}

/** 無入力で落ち着かせてから定常電流を入れ、LENGTH までを STEP ごとに返す。 */
export function response(): ResponseSample[] {
  const size = initial().length;
  const options = { relativeTolerance: 1e-7, absoluteTolerance: 1e-8, maxStepSize: 0.02, maxSteps: 1000000 };
  const settle = new Solver((_t, y) => fullDerivative(y, 0), size, options);
  const settled = settle.integrate(-WARMUP, initial())(0);
  const solver = new Solver((t, y) => fullDerivative(y, current(t)), size, options);
  const evaluate = solver.integrate(0, settled);
  const samples: ResponseSample[] = [];
  for (let i = 0; i <= Math.round(LENGTH / STEP); i++) {
    const time = i * STEP;
    const state = readFull([...evaluate(time)]);
    samples.push({ time, v: state.v, gates: { ...state.gates, q: state.q }, chi: state.chi });
  }
  return samples;
}
