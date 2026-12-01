// Kistler–Gerstner–van Hemmen（1997）の冊の計算。HH、応答カーネル、SRM、一致率 Γ、integrate-and-fire。
// 冊（../kistler-gerstner-van-hemmen.svelte）は状態と図だけを持ち、ここを呼ぶ。

export type State = { v: number; m: number; h: number; n: number };
export type Point = { x: number; y: number };
export type Current = (t: number) => number;
export type Trace = { label: string; points: Point[]; dash?: string };

// ---- Hodgkin–Huxley（原著 表1。静止電位を 0 とする目盛り、C = 1 µF/cm²） ----
const CAPACITY = 1;
const G_NA = 120;
const G_K = 36;
const G_L = 0.3;
const V_NA = 115;
const V_K = -12;
const V_L = 10.6;

/** 原著 表1 の α_n。v = 10 では極限値を返す。 */
function alphaN(v: number): number {
  const x = 1 - 0.1 * v;
  if (Math.abs(x) < 1e-7) return 0.1;
  return (0.1 - 0.01 * v) / (Math.exp(x) - 1);
}

/** 原著 表1 の β_n。 */
function betaN(v: number): number {
  return 0.125 * Math.exp(-v / 80);
}

/** 原著 表1 の α_m。v = 25 では極限値を返す。 */
function alphaM(v: number): number {
  const x = 2.5 - 0.1 * v;
  if (Math.abs(x) < 1e-7) return 1;
  return x / (Math.exp(x) - 1);
}

/** 原著 表1 の β_m。 */
function betaM(v: number): number {
  return 4 * Math.exp(-v / 18);
}

/** 原著 表1 の α_h。 */
function alphaH(v: number): number {
  return 0.07 * Math.exp(-v / 20);
}

/** 原著 表1 の β_h。 */
function betaH(v: number): number {
  return 1 / (Math.exp(3 - 0.1 * v) + 1);
}

/** 式(3.1),(3.2) の右辺。zeta は式(5.1) の温度の因子で、ゲートの式だけに掛かる。 */
export function derivative(s: State, current: number, zeta: number): State {
  const iNa = G_NA * s.m ** 3 * s.h * (s.v - V_NA);
  const iK = G_K * s.n ** 4 * (s.v - V_K);
  const iL = G_L * (s.v - V_L);
  const dv = (current - iNa - iK - iL) / CAPACITY;
  const dm = zeta * (alphaM(s.v) * (1 - s.m) - betaM(s.v) * s.m);
  const dh = zeta * (alphaH(s.v) * (1 - s.h) - betaH(s.v) * s.h);
  const dn = zeta * (alphaN(s.v) * (1 - s.n) - betaN(s.v) * s.n);
  return { v: dv, m: dm, h: dh, n: dn };
}

/** Runge–Kutta の途中の状態 s + k·d。 */
function shifted(s: State, d: State, k: number): State {
  return { v: s.v + k * d.v, m: s.m + k * d.m, h: s.h + k * d.h, n: s.n + k * d.n };
}

/** 4 次の Runge–Kutta で 1 歩進める。 */
export function step(s: State, current: Current, t: number, dt: number, zeta: number): State {
  const k1 = derivative(s, current(t), zeta);
  const k2 = derivative(shifted(s, k1, dt / 2), current(t + dt / 2), zeta);
  const k3 = derivative(shifted(s, k2, dt / 2), current(t + dt / 2), zeta);
  const k4 = derivative(shifted(s, k3, dt), current(t + dt), zeta);
  return {
    v: s.v + (dt / 6) * (k1.v + 2 * k2.v + 2 * k3.v + k4.v),
    m: s.m + (dt / 6) * (k1.m + 2 * k2.m + 2 * k3.m + k4.m),
    h: s.h + (dt / 6) * (k1.h + 2 * k2.h + 2 * k3.h + k4.h),
    n: s.n + (dt / 6) * (k1.n + 2 * k2.n + 2 * k3.n + k4.n),
  };
}

/** 入力 0 の電流。 */
function zero(): number {
  return 0;
}

/** 入力 0 の定常解 ū。長く走らせて落ち着かせる。 */
export function restingState(zeta: number): State {
  let s: State = { v: 0, m: 0.05, h: 0.6, n: 0.32 };
  for (let i = 0; i < 20000; i++) s = step(s, zero, 0, 0.01, zeta);
  return s;
}

export const REST = restingState(1);

/** HH を静止状態から T ms 走らせ、刻み dt ごとの膜電位を返す。 */
export function runHH(current: Current, duration: number, dt: number, zeta = 1, start = REST): Float64Array {
  const count = Math.round(duration / dt);
  const voltage = new Float64Array(count + 1);
  let s = start;
  voltage[0] = s.v;
  for (let i = 0; i < count; i++) {
    s = step(s, current, i * dt, dt, zeta);
    voltage[i + 1] = s.v;
  }
  return voltage;
}

/** HH の発火時刻。原著に合わせ、活動電位の最大の時刻を取る。 */
export function spikePeaks(voltage: Float64Array, dt: number): number[] {
  const times: number[] = [];
  for (let i = 1; i < voltage.length - 1; i++) {
    const top = voltage[i] > 50 && voltage[i] >= voltage[i - 1] && voltage[i] > voltage[i + 1];
    if (top) times.push(i * dt);
  }
  return times;
}

/** 膜電位の from〜to ms を 1500 点ほどに間引いた系列。 */
function trace(
  label: string,
  voltage: Float64Array,
  dt: number,
  from: number,
  to: number,
  offset = 0,
): { label: string; points: Point[] } {
  const points: Point[] = [];
  const first = Math.max(0, Math.round(from / dt));
  const last = Math.min(voltage.length - 1, Math.round(to / dt));
  const stride = Math.max(1, Math.round((last - first) / 1500));
  for (let i = first; i <= last; i += stride) points.push({ x: i * dt + offset, y: voltage[i] });
  return { label, points };
}

// ---- 入力電流（§3.1）。2 ms ごとのガウス乱数を線形につなぐ ----

/** 再現できる乱数（mulberry32）。 */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return function next(): number {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 平均 0・標準偏差 σ の値を 2 ms ごとに引き、線形補間した I(t)。 */
export function fluctuatingCurrent(sigma: number, duration: number, seed: number): Current {
  const next = random(seed);
  const count = Math.ceil(duration / 2) + 2;
  const values = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const u1 = Math.max(next(), 1e-12);
    const u2 = next();
    values[i] = sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
  return function current(t: number): number {
    const k = Math.floor(t / 2);
    const f = t / 2 - k;
    return values[k] * (1 - f) + values[k + 1] * f;
  };
}

// ---- カーネル（§2.4、式(2.7)〜(2.9)） ----
export const DT = 0.01;
const PULSE_WIDTH = 0.1;
const KERNEL_LENGTH = 40;
export const KERNEL_STEP = 0.1;
const KERNEL_COUNT = Math.round(KERNEL_LENGTH / KERNEL_STEP);
const STRONG = 15;
const WEAK = 0.1;
const OFFSET_STEP = 0.5;
const OFFSET_MAX = 40;

/** 時刻 t0 からの幅 τ、強さ c（電荷 µA·ms/cm²）の矩形パルス c·i_{t0}(t)。 */
export function pulse(t: number, t0: number, strength: number): number {
  if (t >= t0 && t < t0 + PULSE_WIDTH) return strength / PULSE_WIDTH;
  return 0;
}

/** ε0^(1)(s) = {u[c i_0](s) − ū}/c（§2.4）。 */
function linearKernel(zeta: number): Float64Array {
  const rest = restingState(zeta);
  function current(t: number): number {
    return pulse(t, 0, WEAK);
  }
  const voltage = runHH(current, KERNEL_LENGTH + 1, DT, zeta, rest);
  const kernel = new Float64Array(KERNEL_COUNT + 1);
  for (let j = 0; j <= KERNEL_COUNT; j++) kernel[j] = (voltage[Math.round((j * KERNEL_STEP) / DT)] - rest.v) / WEAK;
  return kernel;
}

/** η を作る軌道。t = 0 に強いパルスを入れて発火させる（§2.4 の最後の段落）。 */
function spikeRun(zeta: number): Float64Array {
  const rest = restingState(zeta);
  function current(t: number): number {
    return pulse(t, 0, STRONG);
  }
  const voltage = runHH(current, 80, DT, zeta, rest);
  for (let i = 0; i < voltage.length; i++) voltage[i] -= rest.v;
  return voltage;
}

/** 式(2.7),(2.8)。強いパルスの d ms 後に弱いパルスを足した差 δu を、d ごとに並べた表。 */
function improvedKernelTable(): Float64Array[] {
  function reference(t: number): number {
    return pulse(t, 0, STRONG);
  }
  const base = runHH(reference, OFFSET_MAX + KERNEL_LENGTH + 1, DT);
  const table: Float64Array[] = [];
  for (let d = 0; d <= OFFSET_MAX + 1e-9; d += OFFSET_STEP) {
    const offset = d;
    function probed(t: number): number {
      return pulse(t, 0, STRONG) + pulse(t, offset, WEAK);
    }
    const voltage = runHH(probed, offset + KERNEL_LENGTH + 1, DT);
    const row = new Float64Array(KERNEL_COUNT + 1);
    for (let j = 0; j <= KERNEL_COUNT; j++) {
      const k = Math.round((offset + j * KERNEL_STEP) / DT);
      row[j] = (voltage[k] - base[k]) / WEAK;
    }
    table.push(row);
  }
  return table;
}

export const EPS0 = linearKernel(1);
export const SPIKE = spikeRun(1);
export const EPS1 = improvedKernelTable();

/** η の軌道が形式的なしきい値 ϑ を越える時刻（パルスの始まりから）。 */
export function crossingTime(theta: number): number {
  for (let i = 1; i < SPIKE.length; i++) {
    if (SPIKE[i - 1] < theta && SPIKE[i] >= theta)
      return (i - 1 + (theta - SPIKE[i - 1]) / (SPIKE[i] - SPIKE[i - 1])) * DT;
  }
  return 0;
}

/** η1(σ)。σ はしきい値を越えた時刻からの経過。 */
export function eta(sigma: number, lead: number): number {
  const x = (sigma + lead) / DT;
  const i = Math.floor(x);
  if (i < 0 || i + 1 >= SPIKE.length) return 0;
  return SPIKE[i] + (x - i) * (SPIKE[i + 1] - SPIKE[i]);
}

/** ε1^(1)(σ; s)。入力が発火の d = σ − s 後に来た表の行を引く。表の外は ε0^(1)（式(2.9)）。 */
export function improvedKernel(sigma: number, j: number, lead: number): number {
  const d = sigma + lead - j * KERNEL_STEP;
  if (d < 0 || d > OFFSET_MAX) return EPS0[j];
  return EPS1[Math.round(d / OFFSET_STEP)][j];
}

// ---- Spike Response Model（式(4.2)）としきい値の判定（§3.2.3） ----
export type Score = { spikes: number[]; coincident: number; wrong: number; missed: number };

/**
 * 式(4.2) を刻み 0.1 ms で解き、u が下から ϑ を越えたら発火させる。発火時刻は越えた時刻 + δ。
 * reference に HH の発火時刻を渡すと §4.1 の補正をする（外した発火の位置に η を置き、余計な発火では η を置かない）。
 */
export function runSRM(
  current: Current,
  duration: number,
  theta: number,
  delta: number,
  reference: number[] | null,
  improved = true,
): Score {
  const lead = crossingTime(theta);
  const count = Math.round(duration / KERNEL_STEP);
  const input = new Float64Array(count + 1);
  for (let i = 0; i <= count; i++) input[i] = current(i * KERNEL_STEP);
  let fired = -1e9;
  let previous = -1e9;
  let next = 0;
  const score: Score = { spikes: [], coincident: 0, wrong: 0, missed: 0 };
  for (let i = 0; i <= count; i++) {
    const t = i * KERNEL_STEP;
    const sigma = t - fired;
    let u = eta(sigma, lead);
    for (let j = 0; j <= KERNEL_COUNT && j <= i; j++) {
      const kernel = improved ? improvedKernel(sigma, j, lead) : EPS0[j];
      u += kernel * input[i - j] * KERNEL_STEP;
    }
    if (reference) {
      while (next < reference.length && reference[next] + 2 < t + delta) {
        score.missed++;
        fired = reference[next] - delta;
        next++;
      }
    }
    const crossed = previous < theta && u >= theta && sigma > 2;
    if (crossed) {
      const time = t + delta;
      score.spikes.push(time);
      if (!reference) fired = t;
      else if (next < reference.length && Math.abs(reference[next] - time) <= 2) {
        score.coincident++;
        next++;
        fired = t;
      } else score.wrong++;
    }
    previous = u;
  }
  return score;
}

/** 式(4.1)。K は 4 ms のビンの数。 */
export function coincidenceRate(nHH: number, nModel: number, nCoincident: number, duration: number): number {
  const bins = duration / 4;
  const chance = (nModel * nHH) / bins;
  const normalization = 1 - nHH / bins;
  const numerator = nCoincident - chance;
  const denominator = 0.5 * (nHH + nModel);
  return numerator / denominator / normalization;
}

/** 時刻 t0 に強さ 1 のパルスを入れたとき、時刻 t の揺れ ε0(t − t0)。 */
export function response(t0: number, t: number): number {
  const j = Math.round((t - t0) / KERNEL_STEP);
  if (j < 0 || j > KERNEL_COUNT) return 0;
  return EPS0[j];
}

// ---- 補足 足し算と、そのずれ ----

/** 強さ 1 のパルス 1 回の揺れ ε0(s)。 */
export function singleResponseTraces(): Trace[] {
  const points: Point[] = [];
  for (let t = -2; t <= 30; t += 0.1) points.push({ x: t, y: response(0, t) });
  return [{ label: 'ε(s)', points }];
}

/** 0 ms、secondPulse ms、20 ms のパルスの揺れと、その足し算。 */
export function superpositionTraces(secondPulse: number): Trace[] {
  const pulses = [0, secondPulse, 20];
  const traces: Trace[] = [];
  const total: Point[] = [];
  for (let k = 0; k < pulses.length; k++) {
    const points: Point[] = [];
    for (let t = -2; t <= 30; t += 0.1) points.push({ x: t, y: response(pulses[k], t) });
    traces.push({ label: `${pulses[k]} ms のパルスの揺れ`, points, dash: '6 4' });
  }
  for (let t = -2; t <= 30; t += 0.1) {
    let sum = 0;
    for (const t0 of pulses) sum += response(t0, t);
    total.push({ x: t, y: sum });
  }
  traces.unshift({ label: '足し算（膜電位）', points: total, dash: undefined });
  return traces;
}

/** 0 ms と 3 ms に同じ強さ c のパルスを入れ、本物の HH と、1 回ずつの揺れの足し算を並べる。 */
export function pairTraces(strength: number): Trace[] {
  function current(t: number): number {
    return pulse(t, 2, strength) + pulse(t, 5, strength);
  }
  const voltage = runHH(current, 32, DT);
  const real: Point[] = [];
  const added: Point[] = [];
  for (let i = 0; i < voltage.length; i += 10) {
    const t = i * DT - 2;
    real.push({ x: t, y: voltage[i] - REST.v });
    added.push({ x: t, y: strength * (response(0, t) + response(3, t)) });
  }
  return [
    { label: '本物の HH', points: real },
    { label: '1 回ずつの揺れの足し算', points: added, dash: '6 4' },
  ];
}

// ---- 図1 カーネル ----

/** 原著 図1。(a) η1 と、(b) 発火の Δt 後の入力への応答 ε1^(1)(Δt + t; t)。 */
export function kernelCurves(): { eta: Trace[]; eps: Trace[] } {
  const lead = crossingTime(4.7);
  const etaPoints: Point[] = [];
  for (let s = 0; s <= 20; s += 0.05) etaPoints.push({ x: s, y: eta(s, lead) });
  const curves: Trace[] = [];
  const offsets = [
    { label: 'Δt = ∞（ε0）', gap: Infinity },
    { label: 'Δt = 10.5 ms', gap: 10.5 },
    { label: 'Δt = 6.5 ms', gap: 6.5 },
  ];
  for (const offset of offsets) {
    const points: Point[] = [{ x: -1, y: 0 }];
    for (let j = 0; j <= 200; j++) {
      const value = offset.gap === Infinity ? EPS0[j] : improvedKernel(offset.gap + j * KERNEL_STEP, j, lead);
      points.push({ x: j * KERNEL_STEP, y: value });
    }
    curves.push({ label: offset.label, points });
  }
  return { eta: [{ label: 'η1', points: etaPoints }], eps: curves };
}

// ---- 図2 しきい値 ----

/** 原著 図2。t = 10 ms から 1 ms の矩形電流（振幅 amplitude µA/cm²）を入れた膜電位。 */
export function thresholdTraces(amplitude: number): Trace[] {
  function current(t: number): number {
    return t >= 10 && t < 11 ? amplitude : 0;
  }
  const voltage = runHH(current, 30, 0.01);
  return [trace(`${amplitude.toFixed(2)} µA/cm²`, voltage, 0.01, 5, 30)];
}

// ---- 図3 揺らぐ電流での HH ----

export type TrainFigure = { input: Trace[]; voltage: Trace[]; histogram: Trace[]; rate: number };

/** 原著 図3。標準偏差 σ の揺らぐ電流で HH を 20 s 回し、入力・膜電位・発火間隔の分布・発火率を返す。 */
export function hhTrain(noiseSigma: number): TrainFigure {
  const duration = 20000;
  const current = fluctuatingCurrent(noiseSigma, duration + 10, 1);
  const voltage = runHH(current, duration, 0.025);
  const peaks = spikePeaks(voltage, 0.025);
  const bins = new Array(50).fill(0);
  for (let i = 1; i < peaks.length; i++) {
    const k = Math.floor((peaks[i] - peaks[i - 1]) / 2.5);
    if (k < bins.length) bins[k]++;
  }
  const histogram: Point[] = [];
  for (let k = 0; k < bins.length; k++) {
    histogram.push({ x: k * 2.5, y: bins[k] });
    histogram.push({ x: (k + 1) * 2.5, y: bins[k] });
  }
  const input: Point[] = [];
  for (let t = 0; t <= 1000; t += 0.5) input.push({ x: t, y: current(t) });
  return {
    input: [{ label: 'I(t)', points: input }],
    voltage: [trace('HH', voltage, 0.025, 0, 1000)],
    histogram: [{ label: 'ISI', points: histogram }],
    rate: peaks.length / (duration / 1000),
  };
}

// ---- 図5・図6 展開の比較 ----
const COMPARE_LENGTH = 1000;
export const compareCurrent = fluctuatingCurrent(3, COMPARE_LENGTH + 10, 1);
const compareVoltage = runHH(compareCurrent, COMPARE_LENGTH, 0.025);
export const comparePeaks = spikePeaks(compareVoltage, 0.025);

/** 刻み 0.1 ms の入力で ∫ds ε(s) I(t − s) を計算する。after を渡すと、その発火からの ε1 と η を使う。 */
export function expansion(from: number, to: number, after: number | null, improved: boolean, theta: number): Point[] {
  const lead = crossingTime(theta);
  const points: Point[] = [];
  for (let t = from; t <= to; t += 0.1) {
    const sigma = after === null ? Infinity : t - after;
    let u = after === null ? 0 : eta(sigma, lead);
    for (let j = 0; j <= KERNEL_COUNT; j++) {
      const kernel = after !== null && improved ? improvedKernel(sigma, j, lead) : EPS0[j];
      u += kernel * compareCurrent(Math.max(0, t - j * KERNEL_STEP)) * KERNEL_STEP;
    }
    points.push({ x: t, y: u });
  }
  return points;
}

/** HH の発火のうち、前 40 ms と後 25 ms に他の発火の無い最初のもの（原著 図5 と同じく孤立したスパイク）。 */
export function isolatedSpike(): number {
  for (let i = 1; i < comparePeaks.length - 1; i++) {
    const quietBefore = comparePeaks[i] - comparePeaks[i - 1] > 40;
    const quietAfter = comparePeaks[i + 1] - comparePeaks[i] > 25;
    if (quietBefore && quietAfter && comparePeaks[i] > 100) return comparePeaks[i];
  }
  return comparePeaks[0];
}

export type ExpansionFigure = { peak: number; overview: Trace[]; before: Trace[]; during: Trace[]; after: Trace[] };

/** 原著 図5・図6。孤立した発火の前・最中・直後で、HH と 1 次の展開を並べる。 */
export function expansionComparison(): ExpansionFigure {
  const peak = isolatedSpike();
  const crossing = peak - 2.15;
  const before = [
    trace('HH', compareVoltage, 0.025, peak - 40, peak - 3),
    { label: '1 次の Volterra 展開（ε0）', points: expansion(peak - 40, peak - 3, null, false, 4.7), dash: '6 4' },
  ];
  const during = [
    trace('HH', compareVoltage, 0.025, peak - 8, peak + 20),
    { label: '1 次の Volterra 展開（ε0）', points: expansion(peak - 8, peak + 20, null, false, 4.7), dash: '6 4' },
  ];
  const after = [
    trace('HH', compareVoltage, 0.025, peak, peak + 20),
    { label: 'η1 + ε0', points: expansion(peak, peak + 20, crossing, false, 4.7), dash: '6 4' },
    { label: 'η1 + ε1', points: expansion(peak, peak + 20, crossing, true, 4.7), dash: '2 3' },
  ];
  const overview = [trace('HH', compareVoltage, 0.025, peak - 40, peak + 20)];
  return { peak, overview, before, during, after };
}

// ---- 図4 2 次のカーネル ----

/**
 * ε0^(2)(s, s − d)。時刻 0 と d に強さ c のパルスを入れ、両方の膜電位から 1 つずつの膜電位を引いて c² で割る。
 * 2 つ目だけの膜電位は、1 つ目だけの膜電位を d ずらしたものに等しい。
 */
export function secondOrderSlice(gap: number): Point[] {
  const strength = 0.25;
  function single(t: number): number {
    return pulse(t, 0, strength);
  }
  function both(t: number): number {
    return pulse(t, 0, strength) + pulse(t, gap, strength);
  }
  const one = runHH(single, 22, DT);
  const two = runHH(both, 22, DT);
  const points: Point[] = [];
  for (let i = Math.round((gap + 0.3) / DT); i <= Math.round(20 / DT); i += 5) {
    const shifted = i - Math.round(gap / DT);
    const value = (two[i] - one[i] - one[shifted] + REST.v) / (strength * strength);
    points.push({ x: i * DT, y: value });
  }
  return points;
}

/** 原著 図4。2 つ目のパルスの遅れ 0, 2, 4, 8 ms ごとの ε0^(2) の切り口。 */
export function secondOrderTraces(): Trace[] {
  const traces: Trace[] = [];
  const dashes = ['', '6 4', '2 3', '8 3 2 3'];
  const gaps = [0, 2, 4, 8];
  for (let k = 0; k < gaps.length; k++)
    traces.push({
      label: `2 つ目が ${gaps[k]} ms 遅れる`,
      points: secondOrderSlice(gaps[k]),
      dash: dashes[k] || undefined,
    });
  return traces;
}

// ---- 3.2.3 しきい値 ----

export type CrossingFigure = { peak: number; crossing: number; traces: Trace[] };

/** §3.2.3。1 次の展開 u が ϑ = 4.7 mV を下から越えた時刻と、HH の頂点を並べる。 */
export function thresholdCrossingFigure(): CrossingFigure {
  const peak = isolatedSpike();
  const expanded = expansion(peak - 15, peak + 3, null, false, 4.7);
  let crossing = peak;
  for (let k = 1; k < expanded.length; k++) {
    if (expanded[k - 1].y < 4.7 && expanded[k].y >= 4.7) {
      crossing = expanded[k].x;
      break;
    }
  }
  return {
    peak,
    crossing,
    traces: [
      trace('HH', compareVoltage, 0.025, peak - 15, peak + 3),
      { label: '1 次の展開 u', points: expanded, dash: '6 4' },
    ],
  };
}

// ---- §4 の SRM のしきい値と遅れ ----
/** σ = 3 の 10 s で格子を探して Γ が最大だった値。原著は ϑ = 4.7 mV、δ = 2.15 ms。 */
export const gammaTheta = 4.25;
export const gammaDelta = 3;

// ---- 図7 発火率ごと ----
export type SweepRow = { sigma: number; nHH: number; nSRM: number; coincident: number; gamma: number };

/** 原著 図7。σ = 2.25〜4 で 10 s ずつ回す（原著は各 10 回の平均、ここは 1 回）。 */
export function gammaSweep(): SweepRow[] {
  const rows: SweepRow[] = [];
  for (const sigma of [2.25, 2.5, 3, 3.5, 4]) {
    const duration = 10000;
    const current = fluctuatingCurrent(sigma, duration + 10, 2);
    const hh = spikePeaks(runHH(current, duration, 0.025), 0.025);
    const score = runSRM(current, duration, gammaTheta, gammaDelta, hh);
    const nModel = score.spikes.length;
    rows.push({
      sigma,
      nHH: hh.length,
      nSRM: nModel,
      coincident: score.coincident,
      gamma: coincidenceRate(hh.length, nModel, score.coincident, duration),
    });
  }
  return rows;
}

// ---- 図8 integrate-and-fire との比較 ----

/**
 * 式(2.5),(2.6) の integrate-and-fire。τ du/dt = −u + I、発火で u0 へ戻す。
 * dynamic なら ϑ(σ) = −η1(σ)（σ > 5 ms）、σ < 5 ms では発火させない。
 */
export function runIF(current: Current, duration: number, reference: number[], dynamic: boolean, delta: number): Score {
  const tau = 1;
  const reset = -3;
  const base = dynamic ? 3.05 : 2.35;
  const lead = crossingTime(4.7);
  const dt = 0.05;
  let u = 0;
  let fired = -1e9;
  let next = 0;
  let wasAbove = false;
  const score: Score = { spikes: [], coincident: 0, wrong: 0, missed: 0 };
  for (let t = 0; t <= duration; t += dt) {
    u += (dt / tau) * (-u + current(t));
    const sigma = t - fired;
    let threshold = base;
    if (dynamic) threshold = sigma < 5 ? Infinity : base - eta(sigma, lead);
    while (next < reference.length && reference[next] + 2 < t + delta) {
      score.missed++;
      fired = reference[next] - delta;
      u = reset;
      next++;
    }
    const above = u >= threshold;
    const crossed = above && !wasAbove;
    wasAbove = above;
    if (crossed) {
      const time = t + delta;
      score.spikes.push(time);
      if (next < reference.length && Math.abs(reference[next] - time) <= 2) {
        score.coincident++;
        next++;
        fired = t;
        u = reset;
      } else score.wrong++;
    }
  }
  return score;
}

export type ModelRow = { label: string; gamma: number };

/** 原著 図8。σ = 3 の 10 s で、i&f、動くしきい値の i&f*、SRM の Γ を比べる。 */
export function modelGammas(): ModelRow[] {
  const duration = 10000;
  const current = fluctuatingCurrent(3, duration + 10, 3);
  const hh = spikePeaks(runHH(current, duration, 0.025), 0.025);
  const plain = runIF(current, duration, hh, false, gammaDelta);
  const dynamic = runIF(current, duration, hh, true, gammaDelta);
  const srm = runSRM(current, duration, gammaTheta, gammaDelta, hh);
  return [
    { label: 'i&f', gamma: coincidenceRate(hh.length, plain.spikes.length, plain.coincident, duration) },
    { label: 'i&f*', gamma: coincidenceRate(hh.length, dynamic.spikes.length, dynamic.coincident, duration) },
    { label: 'SRM', gamma: coincidenceRate(hh.length, srm.spikes.length, srm.coincident, duration) },
  ];
}
