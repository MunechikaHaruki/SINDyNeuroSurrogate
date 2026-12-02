// Svelte のページ traub-inputs（../traub-inputs.svelte）の計算。二つの入力電流（Kistler 1997 §3.1 の揺らぐ電流と、prior-work で KAM を試した準周期の電流）を作り、
// Traub の単一区画（元の 11 状態系。右辺は ../prior-work/traub.ts）に入れて積分する。DOM に触らない。代表の値は隣の model.test.ts が固定する。
import { Solver } from 'odex';
import { fullDerivative, readFull, spikes, steadyState, type Sample } from '../prior-work/traub.ts';

/** 時刻 t（ms）の注入電流（µA/cm²）。 */
export type Current = (t: number) => number;
/** Kistler の揺らぐ電流のパラメータ。平均 μ と標準偏差 σ（µA/cm²）、値を引く間隔 Δ（ms）、乱数の種。 */
export type Kistler = { mean: number; sigma: number; interval: number; seed: number };
/** 準周期の電流のパラメータ。平均 I₀ と振幅 A（µA/cm²）、基本の周期 T（ms）。 */
export type Kam = { mean: number; amplitude: number; period: number };
/** 時刻（ms）と値の点。 */
export type Point = { x: number; y: number };
/** 積分の結果。膜電位と電流の線、発火の時刻（ms）。 */
export type Response = { voltage: Point[]; current: Point[]; spikes: number[] };

/** 入力の前に無入力で落ち着かせる時間（ms）。 */
const WARMUP = 200;
/** 標本の間隔（ms）。 */
const SAMPLE_STEP = 0.1;

/** 再現できる一様乱数 [0, 1)（mulberry32）。 */
function uniform(seed: number): () => number {
  let a = seed >>> 0;
  return function (): number {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** 標準正規乱数 ξ ~ N(0, 1) を引く関数（Box–Muller）。 */
function gaussian(seed: number): () => number {
  const next = uniform(seed);
  return function (): number {
    const u1 = 1 - next();
    const u2 = next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

/** 節の値 I_k = μ + σ ξ_k（k = 0, 1, …）を、長さ duration を覆う数だけ引く。 */
export function kistlerKnots(config: Kistler, duration: number): number[] {
  const draw = gaussian(config.seed);
  const count = Math.ceil(duration / config.interval) + 1;
  const values: number[] = [];
  for (let k = 0; k < count; k++) values.push(config.mean + config.sigma * draw());
  return values;
}
/** Kistler 1997 §3.1：節 t_k = kΔ の値を線形補間した I(t) = I_k + (I_{k+1} − I_k)(t − t_k)/Δ。 */
export function kistlerCurrent(config: Kistler, duration: number): Current {
  const knots = kistlerKnots(config, duration);
  return function (t: number): number {
    const k = Math.min(Math.floor(t / config.interval), knots.length - 2);
    const fraction = (t - k * config.interval) / config.interval;
    const left = knots[k];
    const right = knots[k + 1];
    return left + (right - left) * fraction;
  };
}
/** prior-work の準周期の電流：I(t) = I₀ + (A/1.5)[sin(2πt/T) + ½ sin(2π√2 t/T)]。 */
export function kamCurrent(config: Kam): Current {
  return function (t: number): number {
    const slow = Math.sin((2 * Math.PI * t) / config.period);
    const fast = 0.5 * Math.sin((2 * Math.PI * Math.SQRT2 * t) / config.period);
    return config.mean + (config.amplitude * (slow + fast)) / 1.5;
  };
}

/** V = −60 mV の定常状態から無入力で 200 ms 落ち着かせ、電流 current を duration ms 入れて 0.1 ms ごとの標本を返す。 */
export function simulate(current: Current, duration: number): Sample[] {
  const options = { relativeTolerance: 1e-7, absoluteTolerance: 1e-8, maxStepSize: 0.1, maxSteps: 200000 };
  // 待機と入力の境界をまたいで補間しないよう、積分器を二つに分ける。
  const settle = new Solver((_t, y) => fullDerivative(y, 0), 11, options);
  const settled = settle.integrate(-WARMUP, steadyState(-60))(0);
  const solver = new Solver((t, y) => fullDerivative(y, current(t)), 11, options);
  const evaluate = solver.integrate(0, settled);
  const samples: Sample[] = [];
  for (let i = 0; i <= Math.round(duration / SAMPLE_STEP); i++) {
    const time = i * SAMPLE_STEP;
    const state = Array.from(evaluate(time));
    if (!state.every(Number.isFinite)) throw new Error(`非有限の状態: t=${time} ms`);
    samples.push({ time, state });
  }
  return samples;
}
/** 電流を入れた膜電位と電流の線と、発火（0 mV の上向き通過）の時刻。 */
export function respond(current: Current, duration: number): Response {
  const samples = simulate(current, duration);
  const voltage: Point[] = [];
  const input: Point[] = [];
  for (const sample of samples) {
    voltage.push({ x: sample.time, y: readFull(sample.state).v });
    input.push({ x: sample.time, y: current(sample.time) });
  }
  return { voltage, current: input, spikes: spikes(samples) };
}
