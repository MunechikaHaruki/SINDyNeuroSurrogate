// GPU の実測（runs/bench/<実測>/）の答え。実験の実測を宣言の順に 1 本ずつ、run の <細胞の数>/ に置いたツールの出力（bench.py が測ったもの、JAX の memory_stats、nvidia-smi と ncu の CSV）を加工せずに返す。
// それと、ncu が測った 1 ステップの VRAM への書き込みを細胞の数ごとに抜き出した表（./bench/summary.ts）。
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

/** 実験の GPU の実測の一覧。宣言の順に、系列とモデルと run と、済んでいればその生のファイル（細胞の数/ファイルの名前 → 中身。無いものは出さない）とまとめ。 */
export function bench(ctx: Context, request: BenchRequest): BenchReply {
  const plan = planOf(plans(), request.experiment);
  const status = experimentStatus(ctx.runs, plan.id);
  const benches: BenchReply['benches'] = [];
  for (const declared of plan.benches) {
    const found = status.benches.find(b => b.bench === declared.name)!;
    const files: Record<string, string> = {};
    if (found.state === 'done')
      for (const cells of declared.cells)
        for (const file of FILES) {
          const text = ctx.files.text(found.run.id, BENCH.at(cells, file));
          if (text !== null) files[BENCH.at(cells, file)] = text;
        }
    benches.push({
      name: declared.name,
      input: declared.series,
      model: declared.model === 'original' ? null : declared.model,
      run: { state: found.state, run: found.run.id },
      files,
      summary: found.state === 'done' ? summaries(ctx.files, found.run.id, declared.cells) : [],
    });
  }
  return { benches };
}
