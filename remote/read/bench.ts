// GPU の実測（runs/bench/<実測>/）の答え。実験の実測を宣言の順に 1 本ずつ、run の <細胞の数>/ に置いたツールの出力（bench.py が測ったもの、JAX の memory_stats、nvidia-smi と ncu の CSV）の目録と、
// ncu が測った 1 ステップの VRAM への書き込みと 1 細胞あたりの VRAM を細胞の数ごとに抜き出した表（./bench/summary.ts）。ファイルの中身は頼まれた 1 つだけを加工せずに返す。
import type { BenchReply, BenchRequest } from '../../shared/api/bench.ts';
import { BENCH } from '../../shared/runs.ts';
import { experimentStatus } from '../run/status.ts';
import { type Context, planOf, plans } from './lib/context.ts';
import { summaries } from './bench/summary.ts';

/** 細胞の数ごとのディレクトリに置くファイル（書いたツールの順）。 */
const FILES = [
  BENCH.own,
  BENCH.jaxPlaced,
  BENCH.jaxAfter,
  BENCH.smiApps,
  BENCH.smiGpu,
  BENCH.ncu,
  BENCH.ptxas,
  BENCH.cuobjdump,
];

/** 実験の GPU の実測の一覧。宣言の順に、系列とモデルと run と、済んでいればその生のファイルの目録（細胞の数/ファイルの名前と大きさ。無いものは出さない）とまとめ。
 * open を頼めば、そのファイルの中身も返す。 */
export function bench(ctx: Context, request: BenchRequest): BenchReply {
  const plan = planOf(plans(), request.experiment);
  const status = experimentStatus(ctx.runs, plan.id);
  const benches: BenchReply['benches'] = [];
  let opened: BenchReply['opened'] = null;
  for (const declared of plan.benches) {
    const found = status.benches.find(b => b.bench === declared.name)!;
    const files: BenchReply['benches'][number]['files'] = [];
    if (found.state === 'done')
      for (const cells of declared.cells)
        for (const file of FILES) {
          const path = BENCH.at(cells, file);
          const text = ctx.files.text(found.run.id, path);
          if (text === null) continue;
          files.push({ path, bytes: Buffer.byteLength(text) });
          if (request.open?.bench === declared.name && request.open.path === path)
            opened = { bench: declared.name, path, text };
        }
    benches.push({
      name: declared.name,
      input: declared.series,
      model: declared.model === 'original' ? null : declared.model,
      run: { state: found.state, run: found.run.id },
      files,
      summary: found.state === 'done' ? summaries(ctx.files, found.run.id, declared.cells, request.detail) : [],
    });
  }
  return { benches, opened };
}
