// 入力（runs/inputs/<入力>/）の答え。入力の下の run（元のモデル original/ と置き換えた列 <モデル>@<区画>/）だけを読み、実験の系列 1 つを元のモデルと回し終えたモデルの列で並べる。
// 系列の掃引の点は 1 点が入力 1 本（runs/inputs/<点の入力>/）で、点の並びは宣言の順（shared/spec.ts の pointsOf）。
// 返すのは、点ごとの電流と電位の線、原系との指標と発火、頼めば 1 組の潜在空間（原系は列の圧縮器で写した projected/）と、元のモデルの全区画の膜電位・内部電流・ゲート。
import type { Line } from '../../shared/api/common.ts';
import type { InputsReply, InputsRequest, PairCompare, VoltageLine, WholeWaves } from '../../shared/api/inputs.ts';
import { RUN, type WaveMeta, compArray, currentArray, gatesOf, internalArray } from '../../shared/runs.ts';
import { experimentStatus } from '../run/status.ts';
import { type Context, modelOf, planOf, plans } from './lib/context.ts';
import { compOf, comparedOf, seriesOf } from './lib/series.ts';
import { type Span, WAVE, isFraction, line, spanOf, wavesOf } from './lib/waves.ts';
import { learnedPairOf } from './inputs/learned.ts';
import { kamPairOf } from './inputs/kam.ts';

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
  const series = seriesOf(ctx, plan, found, request.input);
  if (!series) throw new Error(`${plan.id} の ${request.input} の元のモデルをまだ回していない点がある`);
  const { input, originals } = series;
  const comp = compOf(input, request.comp);
  const { columns, metrics } = comparedOf(ctx, plan, found, series, comp, request.models);
  const metas = originals.map(o => wavesOf(ctx, o));
  const id = metas[0].names?.[comp] ?? 0;
  const span = spanOf(metas[0], request.window, input.duration);
  const points = originals.map((original, k) => {
    const meta = metas[k];
    const diverged = columns.filter(c => metrics.pairs[c.model]?.[k]?.diverged).map(c => c.model);
    const lost = metrics.lost[k] ?? false;
    const fired = metrics.fired[k];
    if (request.waves === false) return { current: [], voltages: [], diverged, lost, fired };
    const voltages: VoltageLine[] = [
      {
        label: '原系',
        model: null,
        points: line(ctx.files, compArray(original, RUN.waves, meta, WAVE, id, 'V'), span),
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
      current: line(ctx.files, currentArray(original, RUN.waves, meta, WAVE), span),
      voltages,
      diverged,
      lost,
      fired,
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
      original: originals[k],
      meta: metas[k],
    };
    // KAM と学習した学習器を混ぜたモデルは組まないので、系統はモデルに 1 つ
    const kam = modelOf(plan, paired.model).config.groups.every(g => g.rhs === 'kam');
    pair = kam ? kamPairOf(ctx, at, span, request.pair.zoom) : learnedPairOf(ctx, at, span, request.pair.zoom);
  }
  const whole = request.whole
    ? wholeOf(
        ctx,
        originals[pointOf(request.whole.point)],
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
          stuck: row.stuck,
          gamma: row.gamma,
          peak: row.peak,
          lastShift: row.lastShift,
          diverged: metrics.pairs[c.model]?.[k]?.diverged ?? false,
        })),
      ]),
    ),
  };
}
