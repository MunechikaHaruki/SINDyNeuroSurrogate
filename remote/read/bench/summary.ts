// bench の口のまとめの表：GPU の実測の run の ncu の出力から、1 ステップの VRAM への書き込みとレジスタスピルだけを細胞の数ごとの 1 行に抜き出す（区画ごとのカーネルの和）。
import type { BenchSummary, NcuRow } from '../../../shared/api/bench.ts';
import { BENCH } from '../../../shared/runs.ts';
import type { RunFiles } from '../lib/waves.ts';

/** ncu の、1 刻みの global の書き込みと、レジスタから溢れた local の読み書きの指標。 */
const STORE = 'l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum';
const SPILL = ['l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum', 'l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum'];

/** CSV の 1 行の、引用符で囲んだ欄。 */
function quoted(line: string): string[] {
  const fields: string[] = [];
  for (const match of line.matchAll(/"((?:[^"]|"")*)"/g)) fields.push(match[1].replaceAll('""', '"'));
  return fields;
}

/** ncu の CSV（標準出力のまま。==PROF== の行は飛ばす）の、計算に使う列（Kernel Name・Metric Name・Metric Value）だけ。値が数でない行は飛ばす。 */
export function ncuColumns(csv: string): NcuRow[] {
  const lines: string[] = [];
  for (const line of csv.split('\n')) if (line.startsWith('"')) lines.push(line);
  const rows: NcuRow[] = [];
  if (lines.length === 0) return rows;
  const header = quoted(lines[0]);
  const kernel = header.indexOf('Kernel Name');
  const metric = header.indexOf('Metric Name');
  const value = header.indexOf('Metric Value');
  for (const line of lines.slice(1)) {
    const fields = quoted(line);
    const number = Number(fields[value]?.replaceAll(',', ''));
    if (!Number.isFinite(number)) continue;
    rows.push({ kernel: fields[kernel], metric: fields[metric], value: number });
  }
  return rows;
}

/** 指標 metric の、全カーネル（1 刻みの区画ごと）の和。 */
function summed(rows: NcuRow[], metric: string): number {
  let total = 0;
  for (const row of rows) if (row.metric === metric) total += row.value;
  return total;
}

/** 細胞の数 1 つの、ncu の CSV から抜き出した 1 ステップの VRAM への書き込みとレジスタスピルと、その元の列。 */
export function summaryOf(cells: number, ncu: string | null): BenchSummary {
  if (ncu === null) return { cells, storeBytes: null, spillBytes: null, ncu: null };
  const rows = ncuColumns(ncu);
  return {
    cells,
    storeBytes: summed(rows, STORE),
    spillBytes: summed(rows, SPILL[0]) + summed(rows, SPILL[1]),
    ncu: rows,
  };
}

/** GPU の実測の run の、細胞の数ごとの ncu の実測値（細胞の数の順）。 */
export function summaries(files: RunFiles, run: string, cells: number[]): BenchSummary[] {
  const rows: BenchSummary[] = [];
  for (const count of [...cells].sort((a, b) => a - b))
    rows.push(summaryOf(count, files.text(run, BENCH.at(count, BENCH.ncu))));
  return rows;
}
