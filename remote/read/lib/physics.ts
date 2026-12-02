// 区画の型の式だけで決まる値：群の Kepler 1992 の式(10)の左辺と、ゲート 1 本の定常値 x̄(V) と時定数 τ(V)。
// 式は Python（neurosurrogate.physics.kam）だけが持つので、まだ知らない分だけ子プロセスで一度起こし、API が立っている間は覚えておく。
import { PROJECT, PYTHON } from '../../run/places.ts';

/** 頼みの鍵 → 答え（読めなければ null）。 */
const memo = new Map<string, unknown>();

/** 頼みの並びの答え。kind は neurosurrogate.physics.kam の main の頼みの種類、key は頼み 1 つの鍵。 */
function answers<T, R>(kind: string, items: T[], key: (item: T) => string): (R | null)[] {
  const unknown = [
    ...new Map(items.filter(item => !memo.has(`${kind}|${key(item)}`)).map(item => [key(item), item])).values(),
  ];
  if (unknown.length > 0) {
    const done = Bun.spawnSync([...PYTHON, '-m', 'neurosurrogate.physics.kam', kind, JSON.stringify(unknown)], {
      cwd: PROJECT,
      env: { ...process.env, JAX_PLATFORMS: 'cpu' },
    });
    const values = done.exitCode === 0 ? (JSON.parse(done.stdout.toString()) as R[]) : [];
    unknown.forEach((item, i) => memo.set(`${kind}|${key(item)}`, values[i] ?? null));
  }
  return items.map(item => (memo.get(`${kind}|${key(item)}`) as R | undefined) ?? null);
}

/** 群（区画の型とゲート）ごとの式(10)の左辺。 */
export function criteriaOf(groups: { cell: string; gates: string[] }[]): (number | null)[] {
  return answers<{ cell: string; gates: string[] }, number>('criterion', groups, g => `${g.cell}|${g.gates.join(',')}`);
}

/** ゲート 1 本の、膜電位 V の格子の上の定常値と時定数 [ms]。 */
export type GateCurve = { steady: number[]; tau: number[] };

/** ゲートごとの、膜電位の格子 V の上の定常値と時定数。 */
export function gateCurvesOf(cell: string, gates: string[], V: number[]): (GateCurve | null)[] {
  const grid = `${V.length}|${V[0]}|${V.at(-1)}`;
  return answers<{ cell: string; gate: string; V: number[] }, GateCurve>(
    'gates',
    gates.map(gate => ({ cell, gate, V })),
    g => `${g.cell}|${g.gate}|${grid}`,
  );
}
