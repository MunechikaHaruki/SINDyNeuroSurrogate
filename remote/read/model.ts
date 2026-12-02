// model の画面の答え。モデル 1 本の run（runs/models/<モデル>/）の組み立てと演算の回数と、その学習器 1 本（組み立ては ./model/learner.ts）。
// 読むのはモデルの run と、モデルが組んだ学習器の run（runs/parts/<学習器>/）と、学習器の spec が指す学習の入力の元のモデルの run（inputs/<spec.input>/original/。学習しない KAM は持たない）だけ。
import type { CostRow, ModelReply, ModelRequest } from '../../shared/api/model.ts';
import { RUN } from '../../shared/runs.ts';
import type { Spec } from '../../shared/spec.ts';
import { experimentStatus } from '../run/status.ts';
import { type Context, modelOf, planOf, plans } from './lib/context.ts';
import { specAt } from '../run/places.ts';
import { learnerOf } from './model/learner.ts';

/** 演算の並び（summary.json の cost/<側>/<演算>）。 */
const OPS = ['exp', 'div', 'pm', 'mul'];

/** summary.json の演算の回数を、演算ごとの行にする。 */
function costRows(summary: Record<string, number>): CostRow[] {
  return OPS.map(op => ({
    op,
    surrogate: summary[`cost/surrogate/${op}`],
    original: summary[`cost/original/${op}`],
    diff: summary[`cost/surr-orig/${op}`],
  }));
}

/** モデル 1 本の組み立てと演算の回数と、その学習器 1 本（part。省けば最初の学習器）。組み立てはモデルの spec（回す前は送られてきた resolved/ の同じ spec）から読む。
 * 学習器の run をまだ回していなければ learner は null。 */
export function model(ctx: Context, request: ModelRequest): ModelReply {
  const plan = planOf(plans(), request.experiment);
  const declared = modelOf(plan, request.model);
  const built = experimentStatus(ctx.runs, plan.id).models.find(m => m.model === declared.name);
  if (!built) throw new Error(`${plan.id} のモデル ${declared.name} の spec が無い`);
  const { run } = built;
  const done = run.state === 'done';
  const spec = done ? ctx.files.json<Spec>(run.id, RUN.spec) : specAt(run.spec);
  if (spec.kind !== 'model') throw new Error(`${run.id} はモデルの run でない`);
  const part = request.part ?? built.parts[0]?.name;
  if (part !== undefined && !built.parts.some(p => p.name === part)) throw new Error(`${declared.name} は学習器 ${part} を組んでいない`);
  const learner =
    part !== undefined && built.parts.find(p => p.name === part)?.state === 'done'
      ? learnerOf(ctx, { experiment: request.experiment, part, comps: request.comps, window: request.window })
      : null;
  return {
    model: {
      model: declared.name,
      run: { state: run.state, run: run.id },
      cell: spec.cell,
      form: spec.form,
      absorbed: spec.absorbed ?? [],
      parts: built.parts.map(p => p.name),
      cost: done ? costRows(ctx.files.json<Record<string, number>>(run.id, RUN.summary)) : null,
    },
    learner,
  };
}
