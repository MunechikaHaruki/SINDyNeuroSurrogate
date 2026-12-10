// 比べ。run は生データ（波形）だけを持つので、波形から先の量は全部ここが頼まれるたびに純粋関数で計算する：
// 波形 1 本の特徴量（eFEL・0 mV の上向きの横切り・山の平均の形・発散・張り付き）、原系と置き換えた列の点ごとの指標（rmse・mae、ISI の統計、周期の差、形の相関、横切りで数えた差、
// coincidence factor Γ）と、列ごとのまとめ（発火の始まり）。eFEL は Python（neurosurrogate/spikes.py）を子プロセスで起こし、波形を標準入力で渡す。
// 物差しの値（Γ の許容幅 Δ）は COINCIDENCE_WINDOW。run は書き換わらないので、特徴量は run・区画ごとに、答えは頼み方ごとに覚えておく。
import type { Coincidence, ColumnSummary, SpikeTrain } from '../../../shared/api/inputs.ts';
import { type CompressorJson, type DecodeJson, RUN, type WaveMeta, compArray } from '../../../shared/runs.ts';
import { PROJECT, PYTHON } from '../../run/places.ts';
import type { RunFiles } from './waves.ts';

/** Γ で発火が一致したとみなす許容幅 Δ [ms]（2026-10-27 に決めた値）。 */
export const COINCIDENCE_WINDOW = 2;

/** 1 ペア（原系, 置換系）の 1 区画の指標。rows は両方にある指標の [原系, 置換系]、scalars は比べて決まる指標。null は値が無い（nan）。答えには出さず、発散と Γ のまとめに使う。 */
export type PairMetrics = {
  rows: Record<string, [number | null, number | null]>;
  scalars: Record<string, number | null>;
  diverged: boolean;
};
/** 1 点の原系との差。count は 0 mV の横切りで数えた発火回数 [原系, 置換系]、stuck は張り付いていた時間の合計 [ms]（[原系, 置換系]、stuck の関数）、peak は山の平均の差（置換系 − 原系）、lastShift は両方にある最後の山の時刻の差の大きさ、gamma は Γ とその式の各項。 */
export type CrossingRow = {
  count: [number, number];
  stuck: [number, number];
  peak: number | null;
  lastShift: number | null;
  gamma: Coincidence | null;
};

/** 元のモデルとの差（Γ を除く）。 */
export type CrossingDiff = Omit<CrossingRow, 'gamma' | 'stuck'>;
/** 系列 1 つの、原系と置き換えた列の 1 区画の指標の頼み方。originals は点ごとの原系の run の id、columns は列の名前 → 点ごとの run の id（どちらも掃引の点の順。run 1 本が点 1 つ）、
 * delta は Γ の許容幅 Δ [ms]、values は掃引の値（発火の始まりを決める。掃引しなければ空）。 */
export type SeriesRequest = {
  originals: string[];
  columns: Record<string, string[]>;
  comp: string;
  delta: number;
  values: number[];
};
/** 系列の指標。キーは列の名前、並びは掃引の点。trains は原系と列の点ごとの発火、lost は点ごとの原系が発散したか、fired は点ごとの原系の発火の数（0 mV を上向きに横切った数）。 */
export type SeriesMetrics = {
  lost: boolean[];
  fired: number[];
  pairs: Record<string, PairMetrics[]>;
  crossings: Record<string, CrossingRow[]>;
  summaries: Record<string, ColumnSummary>;
  trains: { original: SpikeTrain[]; columns: Record<string, SpikeTrain[]> };
};

/** eFEL の特徴量の名前 → 値の並び（波形 1 本）。null は eFEL の nan。 */
export type Spikes = Record<string, (number | null)[]>;
/** 0 mV を上向きにまたいだ時刻 [ms] と、そのスパイクの山 [mV]。 */
export type Crossings = { times: number[]; peaks: number[] };
/** 波形 1 本の特徴量。shape は山ごとに ±2 ms を切り出して平均した形（切り出せる山が無ければ null）。 */
export type TraceFeatures = { spikes: Spikes; crossings: Crossings; shape: number[] | null; diverged: boolean; stuck: number };
/** 原系と置き換えた列の、1 点の膜電位の差。値が決まらなければ（nan）null。 */
export type Distance = { rmse: number | null; mae: number | null };

/** AP ごとの特徴量（neurosurrogate/spikes.py の AP_FEATURES）。比べる AP は読む側が選ぶ。 */
export const AP_FEATURES = [
  'peak_voltage',
  'AP_amplitude',
  'AP_begin_voltage',
  'AP_rise_rate',
  'AP_fall_rate',
  'AP_duration_half_width',
  'AP_rise_time',
  'AP_fall_time',
  'AHP_depth',
  'AHP_time_from_peak',
];
/** |V| [mV] の発散の閾値（生理的な範囲は ±200 程度）。 */
const DIVERGE_V = 1e3;
/** スパイクの形を切り出す窓の半幅 [ms]。 */
const HALF_WINDOW = 2.0;

/** 張り付きとみなす電位 [mV] と、続く長さ [ms]。発火 1 回がこの電位を越えている時間は 1〜2 ms なので、STUCK_MS を越えて続けば発火でなく張り付き。 */
const STUCK_V = -40;
const STUCK_MS = 5;

/** 有限でない値は null にする（JSON の nan と同じ扱い）。 */
function finite(value: number): number | null {
  return Number.isFinite(value) ? value : null;
}

/** 電位が NaN・無限大を含むか、生理的にあり得ない大きさへ振り切れたか。 */
export function diverged(v: Float64Array): boolean {
  for (const x of v) if (!Number.isFinite(x) || Math.abs(x) > DIVERGE_V) return true;
  return false;
}

/** 張り付いていた時間の合計 [ms]。膜電位が STUCK_V を越えたまま STUCK_MS より長く続いた区間の長さを足す（崩れた縮約が発火のあと高い電位に留まるのを数える）。 */
export function stuck(v: ArrayLike<number>, dt: number): number {
  let total = 0;
  let run = 0;
  for (let i = 0; i <= v.length; i++) {
    if (i < v.length && v[i] > STUCK_V) {
      run++;
      continue;
    }
    if (run * dt > STUCK_MS) total += run * dt;
    run = 0;
  }
  return total;
}

/** 0 mV を上向きにまたいだ時刻 [ms] と、そのスパイクの山 [mV]。eFEL を通さないので、TS の縮約モデルにも同じ物差しを当てられる。 */
export function crossings(v: ArrayLike<number>, dt: number): Crossings {
  const times: number[] = [];
  const peaks: number[] = [];
  for (let i = 1; i < v.length; i++) {
    if (!(v[i - 1] < 0 && v[i] >= 0)) continue;
    times.push(i * dt);
    let top = v[i];
    for (let j = i; j < v.length && v[j] >= 0; j++) top = Math.max(top, v[j]);
    peaks.push(top);
  }
  return { times, peaks };
}

/** 山ごとに ±HALF_WINDOW ms を切り出して平均した形。切り出せる山が無ければ null。 */
export function shape(v: Float64Array, peaks: (number | null)[], dt: number): number[] | null {
  const half = Math.trunc(HALF_WINDOW / dt);
  const sum = new Float64Array(2 * half + 1);
  let count = 0;
  for (const peak of peaks) {
    if (peak === null || peak - half < 0 || peak + half + 1 > v.length) continue;
    for (let i = 0; i < sum.length; i++) sum[i] += v[peak - half + i];
    count++;
  }
  if (count === 0) return null;
  return Array.from(sum, x => x / count);
}

/** 原系と置き換えた列の膜電位の差。 */
export function distance(original: Float64Array, surrogate: Float64Array): Distance {
  let squared = 0;
  let absolute = 0;
  for (let i = 0; i < original.length; i++) {
    const error = original[i] - surrogate[i];
    squared += error * error;
    absolute += Math.abs(error);
  }
  return { rmse: finite(Math.sqrt(squared / original.length)), mae: finite(absolute / original.length) };
}

/** 波形の並びの eFEL の特徴量。Python を一度だけ起こし、波形を続けて標準入力へ流す。 */
export function efel(traces: Float64Array[], dt: number): Spikes[] {
  if (traces.length === 0) return [];
  const header = JSON.stringify(traces.map(v => ({ dt, n: v.length })));
  const input = new Uint8Array(traces.reduce((sum, v) => sum + v.byteLength, 0));
  let at = 0;
  for (const v of traces) {
    input.set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength), at);
    at += v.byteLength;
  }
  const done = Bun.spawnSync([...PYTHON, '-m', 'neurosurrogate.spikes', header], {
    cwd: PROJECT,
    stdin: input,
    env: { ...process.env, JAX_PLATFORMS: 'cpu' },
  });
  if (done.exitCode !== 0) throw new Error(`eFEL が落ちた：${done.stderr.toString()}`);
  return JSON.parse(done.stdout.toString()) as Spikes[];
}

function mean(values: number[]): number {
  let sum = 0;
  for (const x of values) sum += x;
  return sum / values.length;
}

/** 母標準偏差（numpy の np.std）。 */
function std(values: number[]): number {
  const m = mean(values);
  let sum = 0;
  for (const x of values) sum += (x - m) * (x - m);
  return Math.sqrt(sum / values.length);
}

/** null を除いた値。1 つでも null（nan）があれば numpy と同じく結果は nan なので、そのときは undefined。 */
function present(values: (number | null)[] | undefined): number[] | undefined {
  if (!values || values.length === 0) return undefined;
  const list: number[] = [];
  for (const x of values) {
    if (x === null) return undefined;
    list.push(x);
  }
  return list;
}

/** 値の並びの統計。空か nan を含めば null。 */
function stat(values: (number | null)[] | undefined, fn: (values: number[]) => number): number | null {
  const list = present(values);
  return list ? finite(fn(list)) : null;
}

/** Pearson の相関（np.corrcoef）。 */
function correlation(a: number[], b: number[]): number {
  const ma = mean(a);
  const mb = mean(b);
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += (a[i] - ma) * (b[i] - mb);
    aa += (a[i] - ma) * (a[i] - ma);
    bb += (b[i] - mb) * (b[i] - mb);
  }
  return Math.max(-1, Math.min(1, ab / Math.sqrt(aa * bb)));
}

/** 1 ペアの 1 comp の全指標を、両方の特徴量と波形の差から組む。 */
export function compare(o: TraceFeatures, s: TraceFeatures, d: Distance): PairMetrics {
  const oIsi = stat(o.spikes.ISI_values, mean);
  const sIsi = stat(s.spikes.ISI_values, mean);
  return {
    rows: {
      spike_count: [(o.spikes.peak_indices ?? []).length, (s.spikes.peak_indices ?? []).length],
      latency: [o.spikes.time_to_first_spike?.[0] ?? null, s.spikes.time_to_first_spike?.[0] ?? null],
      mean_isi: [oIsi, sIsi],
      std_isi: [stat(o.spikes.ISI_values, std), stat(s.spikes.ISI_values, std)],
    },
    scalars: {
      rmse: d.rmse,
      mae: d.mae,
      periodicity_gap: oIsi === null || sIsi === null ? null : Math.abs(oIsi - sIsi),
      spike_shape_corr: o.shape && s.shape ? finite(correlation(o.shape, s.shape)) : null,
    },
    diverged: s.diverged,
  };
}

/** 波形 1 本の発火：AP の山の時刻と、AP ごとの特徴量。 */
export function trainOf(f: TraceFeatures): SpikeTrain {
  const features: SpikeTrain['features'] = {};
  for (const name of AP_FEATURES) features[name] = f.spikes[name] ?? [];
  return { times: (f.spikes.peak_time ?? []).filter((t): t is number => t !== null), features };
}

/** 0 mV の横切りで数えた、元のモデルとの差。 */
export function crossingDiff(original: Crossings, model: Crossings): CrossingDiff {
  const n = Math.min(original.times.length, model.times.length);
  const peak = original.peaks.length > 0 && model.peaks.length > 0 ? mean(model.peaks) - mean(original.peaks) : null;
  return {
    count: [original.times.length, model.times.length],
    peak,
    lastShift: n > 0 ? Math.abs(model.times[n - 1] - original.times[n - 1]) : null,
  };
}

/** coincidence factor Γ（Kistler et al. 1997 の式(4.1)、https://doi.org/10.1162/neco.1997.9.5.1015）。±Δ 以内で一致した発火の数を偶然の一致で補正する。
 * 1 が完全一致、0 が偶然と同じ。全体を幅 2Δ のビン K 個に分け、偶然の一致を N_model N_original / K、正規化を 1 − N_original / K とする。
 * どちらにも発火が無ければ決まらないので null。duration は波形の長さ [ms]、delta は許容幅 Δ [ms]（物差しは頼む側が決める）。 */
export function coincidence(original: number[], model: number[], duration: number, delta: number): Coincidence | null {
  if (original.length + model.length === 0) return null;
  let matched = 0;
  let j = 0;
  for (const t of original) {
    while (j < model.length && model[j] < t - delta) j++;
    if (j < model.length && model[j] <= t + delta) {
      matched++;
      j++;
    }
  }
  const bins = duration / (2 * delta);
  const expected = (model.length * original.length) / bins;
  const normalization = 1 - original.length / bins;
  const value = (matched - expected) / (0.5 * (original.length + model.length)) / normalization;
  return { value, matched, bins, expected, normalization };
}

/** 発火の始まり（rheobase）。掃引の値を小さい順に見て、初めて発火した値。どこでも発火しなければ null。 */
export function rheobase(values: number[], counts: number[]): number | null {
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const first = order.find(i => counts[i] > 0);
  return first === undefined ? null : values[first];
}

/** 系列の、列ごと・点ごとの原系との指標と、列ごとのまとめ。duration は点ごとの波形の長さ [ms]、values は掃引の値（掃引しなければ空）。 */
export function seriesMetrics(
  original: TraceFeatures[],
  columns: Record<string, TraceFeatures[]>,
  distances: Record<string, Distance[]>,
  duration: number[],
  values: number[],
  delta: number,
): SeriesMetrics {
  const result: SeriesMetrics = {
    lost: original.map(o => o.diverged),
    fired: original.map(o => o.crossings.times.length),
    pairs: {},
    crossings: {},
    summaries: {},
    trains: { original: original.map(trainOf), columns: {} },
  };
  for (const [run, features] of Object.entries(columns)) {
    result.pairs[run] = features.map((f, k) => compare(original[k], f, distances[run][k]));
    // 原系か列が発散した点の Γ は、発散するまでの発火で数えても比べにならないので決まらない（null）とする
    const rows: CrossingRow[] = features.map((f, k) => ({
      ...crossingDiff(original[k].crossings, f.crossings),
      stuck: [original[k].stuck, f.stuck],
      gamma:
        f.diverged || original[k].diverged
          ? null
          : coincidence(original[k].crossings.times, f.crossings.times, duration[k], delta),
    }));
    result.crossings[run] = rows;
    const summary: ColumnSummary = {
      rheobase:
        values.length === 0
          ? [null, null]
          : [
              rheobase(
                values,
                rows.map(r => r.count[0]),
              ),
              rheobase(
                values,
                rows.map(r => r.count[1]),
              ),
            ],
    };
    result.summaries[run] = summary;
    result.trains.columns[run] = features.map(trainOf);
  }
  return result;
}

/** 系列の比べを、読み方 files で組む。特徴量は run・区画ごとに、答えは頼み方ごとに覚えておく。 */
export function seriesComparison(files: RunFiles): (request: SeriesRequest) => SeriesMetrics {
  const known = new Map<string, TraceFeatures>();
  const answers = new Map<string, SeriesMetrics>();

  /** run（入力 1 本）の、区画 comp の膜電位と刻み。 */
  function voltage(run: string, comp: string): { v: Float64Array; dt: number } {
    const meta = files.json<WaveMeta>(run, RUN.meta(RUN.waves));
    const compId = meta.names ? meta.names[comp] : 0;
    if (compId === undefined) throw new Error(`${run} に区画 ${comp} が無い（${Object.keys(meta.names!).join('、')}）`);
    return { v: files.column(compArray(run, RUN.waves, meta, 0, compId, 'V')), dt: meta.dt };
  }

  /** run ごとの、区画 comp の膜電位の特徴量。まだ無い run だけ、刻みごとに eFEL を一度起こす。 */
  function features(runs: string[], comp: string): Map<string, TraceFeatures> {
    const missing = [...new Set(runs.filter(run => !known.has(`${run} ${comp}`)))];
    const read = new Map(missing.map(run => [run, voltage(run, comp)]));
    for (const dt of new Set([...read.values()].map(r => r.dt))) {
      const group = missing.filter(run => read.get(run)!.dt === dt);
      const found = efel(
        group.map(run => read.get(run)!.v),
        dt,
      );
      group.forEach((run, i) => {
        const { v } = read.get(run)!;
        known.set(`${run} ${comp}`, {
          spikes: found[i],
          crossings: crossings(v, dt),
          shape: shape(v, found[i].peak_indices ?? [], dt),
          diverged: diverged(v),
          stuck: stuck(v, dt),
        });
      });
    }
    return new Map(runs.map(run => [run, known.get(`${run} ${comp}`)!]));
  }

  return request => {
    const key = JSON.stringify(request);
    const hit = answers.get(key);
    if (hit) return hit;
    const { originals, columns, comp, delta, values } = request;
    if (!(Number.isFinite(delta) && delta > 0)) throw new Error(`Γ の許容幅 delta ${delta} が正の数でない`);
    for (const [name, runs] of Object.entries(columns))
      if (runs.length !== originals.length) throw new Error(`列 ${name} の点の数が原系と違う`);
    if (values.length !== 0 && values.length !== originals.length) throw new Error('掃引の値の数が点の数と違う');
    const found = features([...originals, ...Object.values(columns).flat()], comp);
    const base = originals.map(run => voltage(run, comp));
    const distances: Record<string, Distance[]> = {};
    const own: Record<string, TraceFeatures[]> = {};
    for (const [name, runs] of Object.entries(columns)) {
      distances[name] = runs.map((run, k) => distance(base[k].v, voltage(run, comp).v));
      own[name] = runs.map(run => found.get(run)!);
    }
    const result = seriesMetrics(
      originals.map(run => found.get(run)!),
      own,
      distances,
      base.map(b => b.v.length * b.dt),
      values,
      delta,
    );
    answers.set(key, result);
    return result;
  };
}

/** 潜在 1 本の decode の曲線（z は増える順）の上で、z = at のゲートの値を線形補間で読む。曲線の端の外は端の値。 */
export function decodeAt(z: number[], values: number[], at: number): number {
  if (at <= z[0]) return values[0];
  const last = z.length - 1;
  if (at >= z[last]) return values[last];
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (z[mid] <= at) lo = mid;
    else hi = mid;
  }
  return values[lo] + ((at - z[lo]) / (z[hi] - z[lo])) * (values[hi] - values[lo]);
}

/**
 * ゲートの値の列 x から、等価電位 v = x̄⁻¹(x) の列 [mV]（Kepler 1992 の §2）。KAM の decoder の曲線（z は ψ の格子、values はそのゲートの x̄(ψ)）を逆に読む。
 * 値がそれまでの最大を越える格子点だけを使って（飽和した後の平らな所は捨てる）線形補間し、値域の外の x は端の電位に寄せる（Python の二分法と同じ）。
 */
export function equivalentOf(z: number[], values: number[], x: Float64Array): Float64Array {
  const rising = values[values.length - 1] > values[0];
  const xs: number[] = [];
  const vs: number[] = [];
  for (let i = 0; i < z.length; i++) {
    const value = rising ? values[i] : -values[i];
    if (xs.length > 0 && value <= xs[xs.length - 1]) continue;
    xs.push(value);
    vs.push(z[i]);
  }
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = Number.isFinite(x[i]) ? decodeAt(xs, vs, rising ? x[i] : -x[i]) : NaN;
  return out;
}

/** 潜在の値からゲートを作り直す関数。潜在が 1 本なら decoder の曲線（compressor/decode.json）を補間し、2 本以上なら PCA だけ平均と主成分の向きから作る。作れなければ null。 */
export function reconstructor(decode: DecodeJson, own: CompressorJson): ((latent: number[]) => number[]) | null {
  if (decode.axes.length === 1) {
    const axis = decode.axes[0];
    return latent => axis.gates.map(values => decodeAt(axis.z, values, latent[0]));
  }
  if (own.kind === 'pca')
    return latent => own.mean.map((m, g) => m + latent.reduce((sum, z, k) => sum + z * own.components[k][g], 0));
  return null;
}

/** 元のゲート gate と作り直したゲート rebuilt の差の RMSE と、元のゲートの振れ幅（有限な時刻だけ）。 */
export function errorOf(gate: Float64Array, rebuilt: Float64Array | null): { rmse: number | null; range: number } {
  let sum = 0;
  let count = 0;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < gate.length; i++) {
    const g = gate[i];
    if (!Number.isFinite(g)) continue;
    min = Math.min(min, g);
    max = Math.max(max, g);
    if (rebuilt === null || !Number.isFinite(rebuilt[i])) continue;
    sum += (g - rebuilt[i]) ** 2;
    count += 1;
  }
  return { rmse: rebuilt === null || count === 0 ? null : Math.sqrt(sum / count), range: max - min };
}

/** 潜在の列 latents（潜在ごとに時刻の並び）から、各時刻のゲートを rebuild で作り直した列（ゲートごと）。作れなければ（rebuild が null）null。 */
export function rebuiltOf(
  rebuild: ((latent: number[]) => number[]) | null,
  latents: Float64Array[],
  gates: number,
): Float64Array[] | null {
  if (rebuild === null) return null;
  const n = latents[0]?.length ?? 0;
  const rebuilt = Array.from({ length: gates }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    const values = rebuild(latents.map(c => c[i]));
    for (let g = 0; g < gates; g++) rebuilt[g][i] = values[g];
  }
  return rebuilt;
}
