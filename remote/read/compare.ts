// 比べ（全部のタブの上のカード）の答え。実験の全部の系列の、掃引の点 × 回し終えたモデルの Γ を 1 つの表に組む。
// 選んでいる系列やモデルには依らない。線も 1 組も返さない（系列 1 つの中身は inputs の口）。
import type { CompareReply, CompareRequest, CompareSeries } from '../../shared/api/compare.ts';
import { experimentStatus } from '../run/status.ts';
import { type Context, planOf, plans, reducedOf } from './lib/context.ts';
import { compOf, comparedOf, seriesOf } from './lib/series.ts';

/** 実験 1 つの比べ。元のモデルをまだ回していない系列は出さず、頼まれた区画を持たない系列はマスを空ける。 */
export function compare(ctx: Context, request: CompareRequest): CompareReply {
  const plan = planOf(plans(), request.experiment);
  const found = experimentStatus(ctx.runs, plan.id);
  const comps = new Set<string>();
  const series: CompareSeries[] = [];
  for (const name of Object.keys(plan.series)) {
    const one = seriesOf(ctx, plan, found, name);
    if (!one) continue;
    const { input } = one;
    for (const c of input.comps) comps.add(c);
    const comp = request.comp && !input.comps.includes(request.comp) ? null : compOf(input, request.comp);
    const cells: CompareSeries['cells'] = {};
    if (comp !== null) {
      const { columns, metrics } = comparedOf(ctx, plan, found, one, comp);
      for (const { model } of columns)
        cells[model] = metrics.crossings[model].map((row, k) => ({
          gamma: row.gamma?.value ?? null,
          diverged: metrics.pairs[model][k].diverged,
        }));
    }
    series.push({ input: name, comp, param: input.param, unit: input.unit, values: input.values, points: input.points, cells });
  }
  if (request.comp && !comps.has(request.comp))
    throw new Error(`${plan.id} のどの系列にも区画 ${request.comp} が無い（${[...comps].join('、')}）`);
  const done = new Set(found.pairs.filter(p => p.state === 'done').map(p => p.model));
  const models = plan.models
    .filter(m => done.has(m.name))
    .map(m => ({ model: m.name, method: m.method, grouping: m.grouping, reduced: reducedOf(m) }));
  return { comps: [...comps], models, series };
}
