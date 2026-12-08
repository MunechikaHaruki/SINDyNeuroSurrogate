// 系列（入力）を見せる口（compare・inputs）がどちらも使う、系列 1 つの引き方：見出し、点ごとの元のモデルの run、比べる区画、回し終えたモデルの列、元のモデルとの指標。
// compare は実験の全部の系列に、inputs は選んだ系列 1 つに使うので、同じ区画の同じマスの値は両方で同じになる。
import type { ColumnView, InputView } from '../../../shared/api/inputs.ts';
import { type ExperimentStatus, type PlanEntry, type PointRun, type RunStatus, pointsOf } from '../../../shared/spec.ts';
import { COINCIDENCE_WINDOW, type SeriesMetrics } from './comparison.ts';
import { type Context, stimulusOf } from './context.ts';
import { wavesOf } from './waves.ts';

/** 実験の系列 1 つの見出し。originals は点ごとの元のモデルの run（宣言の順）、trained はこの入力を学習データにしたモデル。 */
function inputView(
  ctx: Context,
  plan: PlanEntry,
  name: string,
  originals: RunStatus[],
  trained: string[],
): InputView {
  const declared = plan.series[name];
  if (!declared) throw new Error(`${plan.id} に入力 ${name} が無い`);
  const meta = wavesOf(ctx, originals[0].id);
  const { spec, sweep } = declared;
  const units = ctx.files.json<{ units?: Record<string, string> }>(originals[0].id, 'meta.json').units ?? {};
  const unit = sweep ? (units[sweep.param] ?? '') : '';
  return {
    name,
    param: sweep?.param ?? null,
    unit,
    values: sweep?.values ?? [],
    points: sweep ? sweep.values.map(v => `${sweep.param} = ${v} ${unit}`) : ['単発'],
    comps: Object.keys(meta.names ?? { soma: 0 }),
    replaceTargets: declared.replace_targets,
    stimulus: stimulusOf(plan, name),
    duration: meta.n[0] * meta.dt,
    dt: meta.dt,
    spec: {
      target: spec.target,
      current_type: spec.current_type,
      stim: spec.stim ?? 'soma',
      current_params: spec.current_params,
    },
    original: originals.map(o => ({ state: o.state, run: o.id })),
    trained,
  };
}

/** 点の run を宣言の点の順に並べる。宣言の点が resolved/ に無ければ投げる。 */
function ordered(plan: PlanEntry, name: string, points: PointRun[]): RunStatus[] {
  return pointsOf(plan.series[name]).map(({ name: point }) => {
    const found = points.find(p => p.point === point);
    if (!found) throw new Error(`${plan.id} の ${name} の点 ${point} が resolved/ に無い`);
    return found.run;
  });
}

/** 系列の点ごとの元のモデルの状態（宣言の順）。 */
function originalsOf(plan: PlanEntry, found: ExperimentStatus, name: string): RunStatus[] {
  const series = found.series.find(s => s.series === name);
  if (!series) throw new Error(`${found.name} に入力 ${name} が無い`);
  return ordered(plan, name, series.points);
}

/** 系列 1 つの見出しと、点ごとの元のモデルの run（宣言の順）。元のモデルをまだ回していない点があれば null。 */
export function seriesOf(
  ctx: Context,
  plan: PlanEntry,
  found: ExperimentStatus,
  name: string,
): { input: InputView; originals: string[] } | null {
  const originals = originalsOf(plan, found, name);
  if (originals.some(o => o.state !== 'done')) return null;
  const trained = found.models.filter(m => m.train && originals.some(o => o.id === m.train?.id)).map(m => m.model);
  return { input: inputView(ctx, plan, name, originals, trained), originals: originals.map(o => o.id) };
}

/** 比べる区画。頼まれた名前が無ければ投げ、省けば置き換えた区画のうち刺激する区画（無ければ最初に置き換える区画）。 */
export function compOf(input: InputView, comp: string | undefined): string {
  // 省けば、置き換えた区画のうち刺激する区画（発火を測る所）、無ければ最初に置き換える区画
  const stim = input.replaceTargets.includes(input.spec.stim) ? input.spec.stim : undefined;
  const chosen = comp ?? stim ?? input.replaceTargets[0] ?? input.comps[0];
  if (!input.comps.includes(chosen))
    throw new Error(`${input.name} に区画 ${chosen} が無い（${input.comps.join('、')}）`);
  return chosen;
}

/** 系列を全部の点で回し終えたモデルの列（宣言の順）。runs は点ごとの run（宣言の点の順）。models で絞る。 */
function columnsOf(plan: PlanEntry, found: ExperimentStatus, input: string, models?: string[]): ColumnView[] {
  const list: ColumnView[] = [];
  for (const pair of plan.pairs) {
    if (pair.series !== input || (models && !models.includes(pair.model))) continue;
    const status = found.pairs.find(p => p.series === input && p.model === pair.model);
    if (status?.state !== 'done') continue;
    list.push({ model: pair.model, runs: ordered(plan, input, status.points).map(r => r.id) });
  }
  return list;
}

/** 系列 1 つの、区画 comp での、回し終えたモデルの列（models で絞る）と元のモデルとの指標。 */
export function comparedOf(
  ctx: Context,
  plan: PlanEntry,
  found: ExperimentStatus,
  { input, originals }: { input: InputView; originals: string[] },
  comp: string,
  models?: string[],
): { columns: ColumnView[]; metrics: SeriesMetrics } {
  const columns = columnsOf(plan, found, input.name, models);
  const metrics = ctx.metrics({
    originals,
    columns: Object.fromEntries(columns.map(c => [c.model, c.runs])),
    comp,
    delta: COINCIDENCE_WINDOW,
    values: input.values,
  });
  return { columns, metrics };
}
