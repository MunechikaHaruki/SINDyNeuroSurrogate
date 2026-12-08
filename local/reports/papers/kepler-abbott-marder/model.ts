// 冊「Kepler–Abbott–Marder のモデル縮約」の計算。HH のゲート、等価電位（§2・式(1)）、重み付き平均とずれ（§3・式(2),(3)）。

export type Gate = 'm' | 'h' | 'n';
export type Point = { x: number; y: number };

/** 定常値曲線を描く電位の範囲（mV）。 */
export const V_DOMAIN: [number, number] = [-120, 80];

/** ξ/(1 − e^{−ξ})。ξ = 0 では極限値 1 のまわりの展開を返す。 */
export function oneWayFlux(xi: number): number {
  if (Math.abs(xi) < 1e-6) return 1 + xi / 2;
  return xi / (1 - Math.exp(-xi));
}

/** 開く速さ α（1/ms）。別冊「Hodgkin–Huxley モデル」と同じ、静止電位 −65 mV の目盛りの HH。 */
export function alpha(gate: Gate, v: number): number {
  if (gate === 'm') return oneWayFlux((v + 40) / 10);
  if (gate === 'h') return 0.07 * Math.exp(-(v + 65) / 20);
  return 0.1 * oneWayFlux((v + 55) / 10);
}

/** 閉じる速さ β（1/ms）。 */
export function beta(gate: Gate, v: number): number {
  if (gate === 'm') return 4 * Math.exp(-(v + 65) / 18);
  if (gate === 'h') return 1 / (1 + Math.exp(-(v + 35) / 10));
  return 0.125 * Math.exp(-(v + 65) / 80);
}

/** 定常値 x̄(V) = α/(α+β)。 */
export function steady(gate: Gate, v: number): number {
  const a = alpha(gate, v);
  const b = beta(gate, v);
  return a / (a + b);
}

/** 緩和の速さ k(V) = α + β = 1/τ。 */
export function rate(gate: Gate, v: number): number {
  return alpha(gate, v) + beta(gate, v);
}

/** 定常値曲線の傾き x̄'(v)。中心差分で求める。 */
export function slope(gate: Gate, v: number): number {
  const dv = 1e-4;
  return (steady(gate, v + dv) - steady(gate, v - dv)) / (2 * dv);
}

/** 等価電位 v = x̄⁻¹(x)。x̄ は単調なので二分法で解く。 */
export function equivalentPotential(gate: Gate, x: number): number {
  let low = -150;
  let high = 100;
  const rising = steady(gate, high) > steady(gate, low);
  for (let i = 0; i < 60; i++) {
    const middle = (low + high) / 2;
    const below = steady(gate, middle) < x;
    if (below === rising) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
}

/** 原著式(1)の右辺 f(V, v) = k(V)[x̄(V) − x̄(v)] / x̄'(v)。 */
export function equivalentVelocity(gate: Gate, membrane: number, v: number): number {
  const gap = steady(gate, membrane) - steady(gate, v);
  return (rate(gate, membrane) * gap) / slope(gate, v);
}

/** 定常値曲線 x̄(v) を範囲 domain で 0.5 mV ごとに取る。 */
export function steadyPoints(gate: Gate, domain: [number, number]): Point[] {
  const points: Point[] = [];
  for (let v = domain[0]; v <= domain[1]; v += 0.5) points.push({ x: v, y: steady(gate, v) });
  return points;
}

/** 二つのゲート h, n の等価電位と重み。重みの和は 1（α_n = 1 − α_h）。 */
export type Lever = { potentialH: number; potentialN: number; weightH: number };

/** α_n = 1 − α_h。 */
export function weightN(lever: Lever): number {
  return 1 - lever.weightH;
}

/** 原著式(2)の ψ = Σ α_i v_i。 */
export function recovery(lever: Lever): number {
  const termH = lever.weightH * lever.potentialH;
  const termN = weightN(lever) * lever.potentialN;
  return termH + termN;
}

/** 原著式(3)のずれ δ_h = v_h − ψ。 */
export function deviationH(lever: Lever): number {
  return lever.potentialH - recovery(lever);
}

/** 原著式(3)のずれ δ_n = v_n − ψ。 */
export function deviationN(lever: Lever): number {
  return lever.potentialN - recovery(lever);
}

/** 整合性条件の左辺 Σ α_i δ_i。式(2),(3) と Σ α_i = 1 から 0 になる。 */
export function weightedDeviation(lever: Lever): number {
  const termH = lever.weightH * deviationH(lever);
  const termN = weightN(lever) * deviationN(lever);
  return termH + termN;
}
