// 区画の型の式だけで決まる値：ゲート 1 本の定常値 x̄(V) と時定数 τ(V)。
// 式は Python（neurosurrogate.physics.kam）だけが持つので、まだ知らない分だけ子プロセスで一度起こし、API が立っている間は覚えておく。
import { PROJECT, PYTHON } from '../../run/places.ts';

/** ゲート 1 本の、膜電位 V の格子の上の定常値と時定数 [ms]。 */
export type GateCurve = { steady: number[]; tau: number[] };

/** 区画の型・ゲート・格子 → 答え（読めなければ null）。 */
const memo = new Map<string, GateCurve | null>();

/** ゲートごとの、膜電位の格子 V の上の定常値と時定数。 */
export function gateCurvesOf(cell: string, gates: string[], V: number[]): (GateCurve | null)[] {
  const key = (gate: string) => `${cell}|${gate}|${V.length}|${V[0]}|${V.at(-1)}`;
  const unknown = [...new Set(gates)].filter(gate => !memo.has(key(gate)));
  if (unknown.length > 0) {
    const header = JSON.stringify(unknown.map(gate => ({ cell, gate, V })));
    const done = Bun.spawnSync([...PYTHON, '-m', 'neurosurrogate.physics.kam', header], {
      cwd: PROJECT,
      env: { ...process.env, JAX_PLATFORMS: 'cpu' },
    });
    const values = done.exitCode === 0 ? (JSON.parse(done.stdout.toString()) as GateCurve[]) : [];
    unknown.forEach((gate, i) => memo.set(key(gate), values[i] ?? null));
  }
  return gates.map(gate => memo.get(key(gate)) ?? null);
}
