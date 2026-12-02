// 入力（runs/inputs/<入力>/）の答え。入力の下の run（元のモデル original/ と置き換えた列 <モデル>@<区画>/）だけを読み、実験の系列 1 つを元のモデルと回し終えたモデルの列で並べる。
// 系列の掃引の点は 1 点が入力 1 本（runs/inputs/<点の入力>/）で、点の並びは宣言の順（shared/spec.ts の pointsOf）。
// 返すのは、点ごとの電流と電位の線、原系との指標と発火、頼めば 1 組の潜在空間（原系は列の圧縮器で写した projected/）と、元のモデルの全区画の膜電位・内部電流・ゲート。
import type { Line } from '../../shared/api/common.ts';
import type {
  ColumnView,
  InputView,
  InputsReply,
  InputsRequest,
  PairCompare,
  VoltageLine,
  WholeWaves,
} from '../../shared/api/inputs.ts';
import { RUN, type WaveMeta, compArray, currentArray, gatesOf, internalArray } from '../../shared/runs.ts';
import { type ExperimentStatus, type PlanEntry, type PointRun, type RunStatus, pointsOf } from '../../shared/spec.ts';
import { experimentStatus } from '../run/status.ts';
import { COINCIDENCE_WINDOW } from './lib/comparison.ts';
import { type Context, modelOf, planOf, plans, reducedOf, stimulusOf } from './lib/context.ts';
import { criteriaOf } from './lib/physics.ts';
import { type Span, WAVE, isFraction, line, spanOf, wavesOf } from './lib/waves.ts';
import { learnedPairOf } from './inputs/learned.ts';
import { kamPairOf } from './inputs/kam.ts';

/** 実験の系列 1 つの見出し。originals は点ごとの元のモデルの run（宣言の順）、trained はこの入力を学習データにしたモデル。元のモデルをまだ回していない点があれば null。 */
export function inputView(
  ctx: Context,
  plan: PlanEntry,
  name: string,
  originals: RunStatus[],
  trained: string[],
): InputView | null {
  const declared = plan.series[name];
  if (!declared) throw new Error(`${plan.id} に入力 ${name} が無い`);
  if (originals.some(o => o.state !== 'done')) return null;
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
export function originalsOf(plan: PlanEntry, found: ExperimentStatus, name: string): RunStatus[] {
  const series = found.series.find(s => s.series === name);
  if (!series) throw new Error(`${found.name} に入力 ${name} が無い`);
  return ordered(plan, name, series.points);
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
    const model = modelOf(plan, pair.model);
    list.push({
      model: model.name,
      method: model.method,
      grouping: model.grouping,
      reduced: reducedOf(model),
      criterion: null,
      runs: ordered(plan, input, status.points).map(r => r.id),
    });
  }
  // 群分けの式(10)は群をまたいだ最大。群の並びはモデルの学習の設定から引く
  const groupsOf = (name: string) => {
    const config = modelOf(plan, name).config;
    return config.groups.map(g => ({ cell: config.cell, gates: g.gates }));
  };
  const flat = list.flatMap(c => groupsOf(c.model));
  const values = criteriaOf(flat);
  let at = 0;
  for (const c of list) {
    const mine = values.slice(at, (at += groupsOf(c.model).length));
    c.criterion = mine.some(v => v === null) ? null : Math.max(...(mine as number[]));
  }
  return list;
}

/** 掃引の点 1 つの元のモデル original の、区画 comps の膜電位・内部電流・ゲート（0〜1 の状態）とゲートでない状態。 */
function wholeOf(ctx: Context, original: string, meta: WaveMeta, comps: string[], span: Span): WholeWaves {
  const draw = (label: string, ref: Parameters<typeof line>[1]): Line => ({
    label,
    points: line(ctx.files, ref, span),
  });
  const whole: WholeWaves = { voltage: [], internal: [], gates: [], states: [] };
  for (const name of comps) {
    const id = meta.names?.[name];
    if (id === undefined) continue;
    whole.voltage.push(draw(name, compArray(original, RUN.waves, meta, WAVE, id, 'V')));
    if (meta.nodes?.includes(id)) whole.internal.push(draw(name, internalArray(original, RUN.waves, meta, WAVE, id)));
    for (const gate of gatesOf(meta, id)) {
      const ref = compArray(original, RUN.waves, meta, WAVE, id, gate);
      const drawn = draw(comps.length > 1 ? `${gate}（${name}）` : gate, ref);
      (isFraction(ctx.files.column(ref)) ? whole.gates : whole.states).push(drawn);
    }
  }
  return whole;
}

/** 入力 1 つを、回し終えたモデルの列と比べた答え。元のモデルをまだ回していない点があれば投げる。点の番号は宣言の点の順。 */
export function inputs(ctx: Context, request: InputsRequest): InputsReply {
  const all = plans();
  const plan = planOf(all, request.experiment);
  const found = experimentStatus(ctx.runs, plan.id);
  const originals = originalsOf(plan, found, request.input);
  const trained = found.models.filter(m => m.train && originals.some(o => o.id === m.train?.id)).map(m => m.model);
  const input = inputView(ctx, plan, request.input, originals, trained);
  if (!input) throw new Error(`${plan.id} の ${request.input} の元のモデルをまだ回していない点がある`);
  const comp = compOf(input, request.comp);
  const columns = columnsOf(plan, found, request.input, request.models);
  const metrics = ctx.metrics({
    originals: originals.map(o => o.id),
    columns: Object.fromEntries(columns.map(c => [c.model, c.runs])),
    comp,
    delta: COINCIDENCE_WINDOW,
    values: input.values,
  });
  const metas = originals.map(o => wavesOf(ctx, o.id));
  const id = metas[0].names?.[comp] ?? 0;
  const span = spanOf(metas[0], request.window, input.duration);
  const points = originals.map((original, k) => {
    const meta = metas[k];
    const diverged = columns.filter(c => metrics.pairs[c.model]?.[k]?.diverged).map(c => c.model);
    const lost = metrics.lost[k] ?? false;
    if (request.waves === false) return { current: [], voltages: [], diverged, lost };
    const voltages: VoltageLine[] = [
      {
        label: '原系',
        model: null,
        points: line(ctx.files, compArray(original.id, RUN.waves, meta, WAVE, id, 'V'), span),
      },
    ];
    for (const c of columns) {
      if (diverged.includes(c.model)) continue;
      const own = wavesOf(ctx, c.runs[k]);
      voltages.push({
        label: c.model,
        model: c.model,
        points: line(ctx.files, compArray(c.runs[k], RUN.waves, own, WAVE, id, 'V'), span),
      });
    }
    return {
      current: line(ctx.files, currentArray(original.id, RUN.waves, meta, WAVE), span),
      voltages,
      diverged,
      lost,
    };
  });
  const pointOf = (k: number) => Math.min(Math.max(0, k), originals.length - 1);
  const paired = request.pair && columns.find(c => c.model === request.pair!.model);
  if (request.pair && !paired) throw new Error(`${request.input} を ${request.pair.model} でまだ回していない`);
  let pair: PairCompare | null = null;
  if (paired && request.pair) {
    const k = pointOf(request.pair.point);
    const at = {
      model: paired.model,
      run: paired.runs[k],
      comp,
      id,
      projected: input.replaceTargets.includes(comp),
      replaced: !metrics.pairs[paired.model]?.[k]?.diverged,
      original: originals[k].id,
      meta: metas[k],
    };
    // KAM と学習した学習器を混ぜたモデルは組まないので、系統はモデルに 1 つ
    const kam = modelOf(plan, paired.model).config.groups.every(g => g.compressor === 'kam');
    pair = kam ? kamPairOf(ctx, at, span, request.pair.zoom) : learnedPairOf(ctx, at, span, request.pair.zoom);
  }
  const whole = request.whole
    ? wholeOf(
        ctx,
        originals[pointOf(request.whole.point)].id,
        metas[pointOf(request.whole.point)],
        request.whole.comps,
        span,
      )
    : null;
  return {
    input,
    comp,
    columns,
    points,
    summaries: metrics.summaries,
    spikes: metrics.trains,
    pair,
    whole,
    crossings: Object.fromEntries(
      columns.map(c => [
        c.model,
        (metrics.crossings[c.model] ?? []).map((row, k) => ({
          count: row.count,
          gamma: row.gamma,
          peak: row.peak,
          lastShift: row.lastShift,
          diverged: metrics.pairs[c.model]?.[k]?.diverged ?? false,
        })),
      ]),
    ),
  };
}
