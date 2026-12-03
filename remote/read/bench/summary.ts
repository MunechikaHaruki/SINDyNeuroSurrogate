// bench の口のまとめの表：GPU の実測の run の ncu の出力から 1 ステップの VRAM への書き込みとレジスタスピルを、cuobjdump の出力から 1 刻みのカーネルのコードと定数の大きさを、細胞の数ごとの 1 行に抜き出す（区画ごとのカーネルの和）。
import type { BenchSummary, NcuRow, SectionRow } from '../../../shared/api/bench.ts';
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

/** cuobjdump -elf の出力の、セクションの表（Sections: の下。列は Index Offset Size … Name）から、1 刻みのカーネルの機械語（.text.step_comp…）と定数（.nv.constant2.step_comp…）の行の Name と Size。 */
export function sectionColumns(text: string): SectionRow[] {
  const rows: SectionRow[] = [];
  for (const line of text.split('\n')) {
    const fields = line.trim().split(/\s+/);
    const name = fields.at(-1) ?? '';
    if (fields.length < 9 || !(name.startsWith('.text.step_comp') || name.startsWith('.nv.constant2.step_comp')))
      continue;
    rows.push({ name, bytes: Number.parseInt(fields[2], 16) });
  }
  return rows;
}

/** 名前が prefix で始まるセクションの大きさの和。 */
function sectionSum(rows: SectionRow[], prefix: string): number {
  let total = 0;
  for (const row of rows) if (row.name.startsWith(prefix)) total += row.bytes;
  return total;
}

/** 1 細胞あたりの VRAM [B]。持ち越す状態は書き込み量を、カーネルはコードと定数の和を、どちらも細胞の数で割る。どれかが無ければ null。 */
export function perCellOf(
  cells: number,
  storeBytes: number | null,
  codeBytes: number | null,
  constBytes: number | null,
): BenchSummary['perCell'] {
  if (storeBytes === null || codeBytes === null || constBytes === null) return null;
  const state = storeBytes / cells;
  const kernel = (codeBytes + constBytes) / cells;
  return { state, kernel };
}

/** 細胞の数 1 つの、ncu の CSV から抜き出した 1 ステップの VRAM への書き込みとレジスタスピルと、cuobjdump の出力から抜き出したカーネルのコードの大きさと、1 細胞あたりの VRAM。
 * detail なら、それを出した元の列も付ける。 */
export function summaryOf(cells: number, ncu: string | null, cuobjdump: string | null = null, detail = false): BenchSummary {
  const sections = cuobjdump === null ? null : sectionColumns(cuobjdump);
  const codeBytes = sections && sectionSum(sections, '.text.');
  const constBytes = sections && sectionSum(sections, '.nv.constant2.');
  const rows = ncu === null ? null : ncuColumns(ncu);
  const storeBytes = rows && summed(rows, STORE);
  const spillBytes = rows && summed(rows, SPILL[0]) + summed(rows, SPILL[1]);
  return {
    cells,
    storeBytes,
    spillBytes,
    codeBytes,
    constBytes,
    perCell: perCellOf(cells, storeBytes, codeBytes, constBytes),
    ncu: detail ? rows : null,
    sections: detail ? sections : null,
  };
}

/** GPU の実測の run の、細胞の数ごとの ncu の実測値とカーネルのコードの大きさ（細胞の数の順）。detail なら元の列も付ける。 */
export function summaries(files: RunFiles, run: string, cells: number[], detail = false): BenchSummary[] {
  const rows: BenchSummary[] = [];
  for (const count of [...cells].sort((a, b) => a - b))
    rows.push(
      summaryOf(
        count,
        files.text(run, BENCH.at(count, BENCH.ncu)),
        files.text(run, BENCH.at(count, BENCH.cuobjdump)),
        detail,
      ),
    );
  return rows;
}
