// svx の report prior-work の手法の図（kam.svelte）の計算。隣の Traub（traub.ts）で、ゲートの速さ・定常値・傾き・感度・式(10)(11)・定常 I-V 曲線をその場で計算する。
import {
  equilibria,
  flatRanges,
  gateNames,
  rates,
  sensitivity,
  speed,
  steady,
  steadyCurrent,
  steadySlope,
  voltageCriteria,
  type GateName,
} from './traub.ts';

export type Point = { x: number; y: number };
export type Trace = { label: string; points: Point[] };
export type { GateName };

export const VOLTAGE_LABEL = '膜電位 V (mV)';
/** 感度と判定量を描く電位の範囲。端の −75, 55 mV では感度が 0 になり重みが定義できないので、内側だけを描く。 */
export const VOLTAGE_DOMAIN: [number, number] = [-75, 55];
/** ゲートの曲線を描く電位の範囲。 */
export const GATE_DOMAIN: [number, number] = [-100, 60];
/** 感度が正の ψ 群の候補。ψ 群はこの中どうしか、VOLTAGE_GATES どうしで作る。 */
export const RECOVERY_GATES: GateName[] = ['h', 'n', 'a', 'r', 'c'];
/** 感度が負の φ 群の候補。式(11)で一つずつ見る。 */
export const VOLTAGE_GATES: GateName[] = ['m', 's', 'b'];
/** 感度を描くゲート。並びは感度の符号の表と同じ。 */
export const SENSITIVITY_GATES: GateName[] = ['m', 'h', 'n', 'a', 'b', 's', 'r', 'c'];

/** 感度と判定量の電位の格子（0.5 mV ごと）。 */
const GRID: number[] = Array.from({ length: 259 }, (_, i) => -74.5 + i * 0.5);
/** I₀ = 0 の平衡点。左端が静止電位。 */
export const REST = equilibria(0);

/** ゲートごとに、ゲートの電位の範囲で値 f(name, V) を描く線。 */
function gateTraces(f: (name: GateName, v: number) => number): Trace[] {
  return gateNames.map(name => {
    const points: Point[] = [];
    for (let v = GATE_DOMAIN[0]; v <= GATE_DOMAIN[1]; v += 0.5) points.push({ x: v, y: f(name, v) });
    return { label: name, points };
  });
}
/** 選んだゲートごとに、格子の上で値 f(name, V) を描く線。 */
function gridTraces(names: GateName[], prefix: string, f: (name: GateName, v: number) => number): Trace[] {
  return names.map(name => ({ label: `${prefix}・${name}`, points: GRID.map(v => ({ x: v, y: f(name, v) })) }));
}

/** ゲートの速さ k_x(V) = α_x + β_x（ms⁻¹）。 */
export const speedCurves = () => gateTraces((name, v) => speed(rates(v)[name]));
/** ゲートの定常値 x̄(V)。 */
export const steadyCurves = () => gateTraces((name, v) => steady(rates(v)[name]));
/** 定常値の傾き x̄′(V)。 */
export const slopeCurves = () => gateTraces((name, v) => steadySlope(name, v));
/** 全状態が V で定常な点での感度 D_x。 */
export const sensitivityCurves = () => gridTraces(SENSITIVITY_GATES, 'D', sensitivity);
/** 式(11)の左辺。 */
export const criterion11Curves = () => gridTraces(VOLTAGE_GATES, '式(11)', (name, v) => voltageCriteria(name, v).ratio);
/** 定常 I-V 曲線。 */
export const steadyIV = (): Point[] => GRID.map(v => ({ x: v, y: steadyCurrent(v) }));

/** x̄ が平らな範囲を「r：−100 〜 −60 mV」の形に並べる。平らな範囲のないゲートは省く。 */
export function flatSummary(): string {
  const parts: string[] = [];
  for (const name of gateNames)
    for (const range of flatRanges(name, GATE_DOMAIN[0], GATE_DOMAIN[1], 0.1))
      parts.push(`${name}：${range.low} 〜 ${range.high} mV`);
  return parts.join('、') || 'なし';
}

/** 電位 v で組 names を一つの ψ 群にしたときの、各ゲート i の式(10)の左辺。重みは α_j = D_j / ΣD（式(6)）。 */
export function criterion10(names: GateName[], v: number): number[] {
  const d = names.map(name => sensitivity(name, v));
  const k = names.map(name => speed(rates(v)[name]));
  const sumD = d.reduce((sum, x) => sum + x, 0);
  const sumK = k.reduce((sum, x) => sum + x, 0);
  const shared = d.reduce((sum, dj, j) => sum + (dj / sumD) * k[j]!, 0);
  return k.map(ki => Math.abs(shared - ki) / sumK);
}

/** 外部電流 i0 のもとの静止電位（定常 I-V 曲線の左の根）。 */
export const restAt = (i0: number): number => equilibria(i0)[0]!;

/** 2 つ以上のゲートの組をすべて。 */
function subsets(names: GateName[]): GateName[][] {
  const out: GateName[][] = [];
  for (let mask = 1; mask < 1 << names.length; mask++) {
    const group = names.filter((_, i) => mask & (1 << i));
    if (group.length >= 2) out.push(group);
  }
  return out;
}
/** 感度の符号がそろい ψ 群にできる組すべてと、電位 v での式(10)の最大。小さい順。 */
export function rankGroups(v: number): { key: string; worst: number }[] {
  const groups = [...subsets(RECOVERY_GATES), ...subsets(VOLTAGE_GATES)];
  return groups
    .map(g => ({ key: g.join(','), worst: Math.max(...criterion10(g, v)) }))
    .sort((p, q) => p.worst - q.worst);
}

/** 選んだゲートを候補の並びにそろえる。色が選んだ順で入れ替わらないようにする。 */
export const ordered = (selection: GateName[], order: GateName[]) => order.filter(name => selection.includes(name));

/** 電位 v での式(10)の行（ゲート、判定量、重み、感度、速さ）。ゲートが 2 つ未満なら undefined。 */
export function criterion10Rows(
  names: GateName[],
  v: number,
): { name: GateName; consistency: number; weight: number; d: number; k: number }[] | undefined {
  if (names.length < 2) return undefined;
  const consistency = criterion10(names, v);
  const d = names.map(name => sensitivity(name, v));
  const sumD = d.reduce((sum, x) => sum + x, 0);
  return names.map((name, i) => ({
    name,
    consistency: consistency[i]!,
    weight: d[i]! / sumD,
    d: d[i]!,
    k: speed(rates(v)[name]),
  }));
}
