// 答えを組む口がどれも使う、宣言の写しと run の引き方：答えを組むのに要るもの（Context）、宣言の写し（resolved/plans.json）から実験とモデルを引くこと、
// 学習器の run を宣言の名前で引くこと、置換系の run から組んだ学習器の decoder と圧縮器の中身を引くこと。
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { type PlanEntry, type PlanModel, type Plans, type Spec, pointsOf } from '../../../shared/spec.ts';
import { resolvedDir } from '../../run/places.ts';
import { experimentStatus } from '../../run/status.ts';
import type { SeriesMetrics, SeriesRequest } from './comparison.ts';
import type { RunFiles } from './waves.ts';
import { type CompressorJson, type DecodeJson, RUN } from '../../../shared/runs.ts';

/** 答えを組むのに要るもの。runs の置き場、run のファイルの読み方、系列の指標（頼み方ごとに覚える）。 */
export type Context = { runs: string; files: RunFiles; metrics: (request: SeriesRequest) => SeriesMetrics };

/** 宣言の写し。手元が resolved/ と一緒に送る。 */
export function plans(): Plans {
  const file = join(resolvedDir(), 'plans.json');
  if (!existsSync(file)) throw new Error('resolved/plans.json が無い（手元で bun local/resolve.ts write して送る）');
  return JSON.parse(readFileSync(file, 'utf8')) as Plans;
}

/** 実験を id で引く。宣言に無ければ投げる。 */
export function planOf(all: Plans, id: string): PlanEntry {
  const plan = all.experiments.find(e => e.id === id);
  if (!plan) throw new Error(`実験 ${id} が宣言に無い`);
  return plan;
}

/** 実験のモデルを名前で引く。宣言に無ければ投げる。 */
export function modelOf(plan: PlanEntry, name: string): PlanModel {
  const model = plan.models.find(m => m.name === name);
  if (!model) throw new Error(`${plan.id} にモデル ${name} が無い`);
  return model;
}

/** まとめて減らした状態の数。群ごとに ゲートの数 − 潜在の本数 の和と、膜電位へ吸収したゲートの数。 */
export function reducedOf(model: PlanModel): number {
  let reduced = (model.config.absorbed ?? []).length;
  for (const g of model.config.groups) reduced += g.gates.length - g.d;
  return reduced;
}

/** 系列の刺激が入る区間 [ms]（最初の点の入力で読む。duration を掃引しても決まる）。前後の silence_duration は電流が 0 の無刺激の区間で、掃引の 0 の点とは別のもの。 */
export function stimulusOf(plan: PlanEntry, series: string): [number, number] {
  const { silence_duration: silence = 0, duration } = pointsOf(plan.series[series])[0].input.spec.current_params;
  return [silence, duration - silence];
}

/** 実験の学習器を宣言の名前で引き、その run の置き場（parts/<id>）を返す。無いかまだ回していなければ投げる。 */
export function learnedRun(runs: string, id: string, name: string): string {
  const found = experimentStatus(runs, planOf(plans(), id).id);
  const run = found.models.flatMap(m => m.parts).find(r => r.name === name);
  if (!run) throw new Error(`${id} に学習器 ${name} が無い`);
  if (run.state !== 'done') throw new Error(`${id} の学習器 ${name} はまだ回していない`);
  return run.id;
}

/** 実験のモデルが学習した入力（学習の系列）の名前。学習しない KAM のモデルは null。 */
export function trainOf(runs: string, id: string, model: string): string | null {
  const built = experimentStatus(runs, planOf(plans(), id).id).models.find(m => m.model === model);
  if (!built) throw new Error(`${id} にモデル ${model} が無い`);
  return built.train?.name ?? null;
}

/** 列 run（置換系）のモデルが持つ学習器の decoder（compressor/decode.json）と圧縮器の中身（compressor/own.json）。置換系の spec が指すモデルの run の spec から、
 * それが指す学習器の run を引く（KAM の学習器も decoder を持つ）。 */
export function learnersOf(ctx: Context, run: string): { decode: DecodeJson; own: CompressorJson }[] {
  const sim = ctx.files.json<Spec>(run, RUN.spec);
  if (sim.kind !== 'sim' || !sim.model) return [];
  const model = ctx.files.json<Spec>(`models/${sim.model.surrogate}`, RUN.spec);
  if (model.kind !== 'model') return [];
  return model.parts.map(hash => ({
    decode: ctx.files.json<DecodeJson>(`parts/${hash}`, RUN.decode),
    own: ctx.files.json<CompressorJson>(`parts/${hash}`, RUN.compressor),
  }));
}
