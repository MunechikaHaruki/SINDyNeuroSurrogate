// 実験のページの bench のタブ（./bench.svelte）の GPU の実測の表の読み方。GPU の実測の答え（計算する機械がツールの出力から集めた行）を系列ごとにまとめ、表に出す値と文字に整える。
import { ask } from '../lib/app/api.ts';
import type { BenchRow } from '../../../shared/api/bench.ts';
import type { ExperimentView } from '../../../shared/api/experiments.ts';

/** 系列 1 つの、モデルごとの GPU の実測の結果（bench は実測の名前）。dt は系列の刻み [ms]。 */
export type SeriesBench = {
  series: string;
  dt: number;
  sets: { label: string; bench: string; original: boolean; rows: BenchRow[] }[];
};

const KIB = 1024;
const MIB = 1024 * 1024;

/** 実験の、済んだ実測の行を読み、系列ごとにまとめる。 */
export async function loadBenches(view: ExperimentView): Promise<SeriesBench[]> {
  const bySeries: SeriesBench[] = [];
  for (const b of view.benches) {
    if (b.state !== 'done') continue;
    const reply = await ask('bench', { experiment: view.id, bench: b.name });
    let entry = bySeries.find(s => s.series === reply.input);
    if (!entry) {
      entry = { series: reply.input, dt: reply.dt, sets: [] };
      bySeries.push(entry);
    }
    entry.sets.push({
      label: reply.model ?? '元のモデル',
      bench: b.name,
      original: reply.model === null,
      rows: reply.rows,
    });
  }
  return bySeries;
}

/** モデルの、ある細胞の数の行。 */
export function rowOf(set: { rows: BenchRow[] }, count: number): BenchRow | undefined {
  for (const row of set.rows) if (row.cells === count) return row;
  return undefined;
}

/** a を b で割った比。どちらかが無ければ undefined。 */
export function ratio(a: number | null | undefined, b: number | null | undefined): number | undefined {
  if (a === null || a === undefined || b === null || b === undefined || b === 0) return undefined;
  return a / b;
}

/** VRAM に置く変数の数（全区画の和）。 */
export function stateCount(row: BenchRow): number {
  let total = 0;
  for (const names of Object.values(row.comp_states)) total += names.length;
  return total;
}

/** バイト数を B・KiB・MiB の文字にする。 */
export function bytes(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—';
  if (value >= MIB) return `${(value / MIB).toFixed(1)} MiB`;
  if (value >= KIB) return `${(value / KIB).toFixed(1)} KiB`;
  return `${value.toFixed(0)} B`;
}

/** 倍率の文字（×1.23）。 */
export function times(value: number | undefined): string {
  return value === undefined ? '—' : `×${value.toFixed(2)}`;
}

/** どれかのモデルで測った細胞の数（小さい順）。 */
export function cellCountsOf(sets: SeriesBench['sets']): number[] {
  const list: number[] = [];
  for (const set of sets) for (const row of set.rows) if (!list.includes(row.cells)) list.push(row.cells);
  return list.sort((a, b) => a - b);
}

/** 比べる相手（元のモデル）の、その細胞の数の行。 */
export function baseOf(sets: SeriesBench['sets'], cells: number): BenchRow | undefined {
  for (const set of sets) if (set.original) return rowOf(set, cells);
  return undefined;
}
