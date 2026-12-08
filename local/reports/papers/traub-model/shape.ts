// 錐体細胞の模式的な形。枝を折れ線で持ち、3D の管と信号の通り道に使う。
// 長さの単位は 10 µm 程度の目安で、実測の形態ではない（Dayan & Abbott 図1.1A の配置を真似る）。

export type Part = 'soma' | 'apical' | 'basal' | 'axon';
export type Point3 = { x: number; y: number; z: number };
/** 1 本の枝。points[0] が細胞体に近い側。 */
export type Branch = { part: Part; points: Point3[]; radius: number };

/** 再現できる乱数（mulberry32）。同じ形を毎回描くため。 */
export function random(seed: number): () => number {
  let state = seed;
  return function () {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function point(x: number, y: number, z: number): Point3 {
  return { x, y, z };
}

/** 始点から方向 (theta, phi) へ、少しずつ曲がりながら伸びる折れ線。 */
export function wander(
  start: Point3,
  theta: number,
  phi: number,
  length: number,
  steps: number,
  rand: () => number,
): Point3[] {
  const points: Point3[] = [start];
  let current = start;
  let t = theta;
  let p = phi;
  for (let i = 0; i < steps; i++) {
    t += (rand() - 0.5) * 0.25;
    p += (rand() - 0.5) * 0.35;
    const step = length / steps;
    const next = point(
      current.x + step * Math.sin(t) * Math.cos(p),
      current.y + step * Math.cos(t),
      current.z + step * Math.sin(t) * Math.sin(p),
    );
    points.push(next);
    current = next;
  }
  return points;
}

export function last(points: Point3[]): Point3 {
  return points[points.length - 1];
}

/** 細胞体の上に尖端樹状突起、下に基底樹状突起と軸索を置いた木を作る。 */
export function pyramidalCell(seed = 7): Branch[] {
  const rand = random(seed);
  const branches: Branch[] = [];

  // 尖端：錐の先から上へ伸びる太い幹、途中の斜めの枝、先端の房。
  const trunk = wander(point(0, 1.2, 0), 0.02, 0, 13, 10, rand);
  branches.push({ part: 'apical', points: trunk, radius: 0.28 });
  for (let k = 0; k < 5; k++) {
    const origin = trunk[2 + k];
    const side = k * 2.4;
    branches.push({ part: 'apical', points: wander(origin, 1.1, side, 3 + rand() * 1.5, 5, rand), radius: 0.09 });
  }
  const top = last(trunk);
  for (let k = 0; k < 4; k++) {
    const tuft = wander(top, 0.55, k * 1.6, 3.5, 5, rand);
    branches.push({ part: 'apical', points: tuft, radius: 0.12 });
    branches.push({ part: 'apical', points: wander(last(tuft), 0.8, k * 1.6 + 0.7, 2.2, 4, rand), radius: 0.07 });
    branches.push({ part: 'apical', points: wander(last(tuft), 0.3, k * 1.6 - 0.6, 2.2, 4, rand), radius: 0.07 });
  }

  // 基底：錐の底から下向きの円錐の中へ広がる細い枝の束。
  for (let k = 0; k < 6; k++) {
    const phi = (k / 6) * 2 * Math.PI;
    const origin = point(0.7 * Math.cos(phi), -0.8, 0.7 * Math.sin(phi));
    const main = wander(origin, Math.PI - 0.9 - rand() * 0.4, phi, 3.5 + rand() * 1.5, 6, rand);
    branches.push({ part: 'basal', points: main, radius: 0.13 });
    branches.push({ part: 'basal', points: wander(last(main), Math.PI - 0.6, phi + 0.5, 2.5, 4, rand), radius: 0.07 });
    branches.push({ part: 'basal', points: wander(last(main), Math.PI - 1.2, phi - 0.5, 2.5, 4, rand), radius: 0.07 });
  }

  // 軸索：底の中央から下へ伸び、途中で側枝を出す。
  const axon = wander(point(0, -1.2, 0), Math.PI - 0.05, 0.3, 15, 14, rand);
  branches.push({ part: 'axon', points: axon, radius: 0.08 });
  branches.push({ part: 'axon', points: wander(axon[6], Math.PI - 1.3, 2.2, 5, 6, rand), radius: 0.05 });
  branches.push({ part: 'axon', points: wander(axon[10], Math.PI - 1.2, 5.0, 4, 5, rand), radius: 0.05 });
  return branches;
}

/** 等価円柱で置き換えたときの区画 1 つ。center は区画の中心、length は軸方向の長さ。 */
export type Compartment = { part: Part; center: Point3; length: number; radius: number };

/** 基底側（長さ 8.8）を下、尖端側（長さ 12）を上に置いた二本の円柱を、それぞれ basal 個と apical 個の区画に切って細胞体の上下につなぐ。 */
export function equivalentCylinders(basal = 8, apical = 10): Compartment[] {
  const cut = (part: Part, count: number, total: number, radius: number, sign: number): Compartment[] =>
    Array.from({ length: count }, (_, k) => ({
      part,
      center: point(0, sign * (1.4 + (total / count) * (k + 0.5)), 0),
      length: (total / count) * 0.92,
      radius,
    }));
  const soma: Compartment = { part: 'soma', center: point(0, 0, 0), length: 2.6, radius: 0.9 };
  return [...cut('basal', basal, 8.8, 0.36, -1), soma, ...cut('apical', apical, 12, 0.43, 1)];
}

/** 曲線の媒介変数を [0, 1] に収める。 */
export function clamp(u: number): number {
  return Math.min(1, Math.max(0, u));
}
