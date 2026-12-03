// 左の目次（実験の目次）と実験の見出し（実験 1 つ）の答え。宣言の写し（resolved/plans.json）と run の状態（../run/status.ts）から、宣言の順に組む。
// 宣言そのものは読まない（手元の local/ は import しない）。読むのは手元が書いて送った plans.json と resolved/ の spec と runs だけ。
import type { ExperimentView, Experiments, NamedRun, Progress, Rerun, RunKind } from '../../shared/api/experiments.ts';
import type { ExperimentStatus, IndexEntry, PlanEntry, State } from '../../shared/spec.ts';
import { scan } from '../run/places.ts';
import { experimentStatus } from '../run/status.ts';
import { COINCIDENCE_WINDOW } from './lib/comparison.ts';
import { planOf, plans } from './lib/context.ts';

/** Γ で「発火の時刻まで合う」とみなす線（見せ方の線で、比べ方の物差しではない）。 */
export const GAMMA_LINE = 0.9;

/** 実験の進み具合。置換できない組は済んだものとして数える。回す run が無ければ未着手。 */
function progressOf(plan: PlanEntry, found: ExperimentStatus): Progress {
  if (Object.keys(plan.series).length === 0) return '未着手';
  const states: State[] = [...found.models.map(m => m.state), ...found.pairs.map(p => p.state)];
  if (states.includes('running')) return '計算中';
  if (!states.includes('todo')) return '結果あり';
  return states.includes('done') ? '途中' : '未着手';
}

/** 回っている run の数（モデルと組）。 */
function runningOf(found: ExperimentStatus): number {
  return [...found.models, ...found.pairs].filter(r => r.state === 'running').length;
}

/** 実験の目次。実験は宣言の順。 */
export function experiments(runs: string): Experiments {
  const all = plans();
  let running = 0;
  const index = scan(runs);
  const entries = all.experiments.map(plan => {
    const found = experimentStatus(runs, plan.id);
    running += runningOf(found);
    return {
      id: plan.id,
      description: plan.description,
      progress: progressOf(plan, found),
      rerun: rerunCost(found, index),
      runs: {
        parts: learnedOf(plan, found).map(r => r.name),
        models: plan.models.map(m => m.name),
        inputs: Object.keys(plan.series),
        bench: plan.benches.map(b => b.name),
      },
    };
  });
  return {
    experiments: entries,
    running,
    runs: index.length,
    measures: { coincidenceWindow: COINCIDENCE_WINDOW, gammaLine: GAMMA_LINE },
  };
}

/** 実験が使う run（学習器・モデル・元のモデル（学習の入力も）・組・GPU の実測）を置き場（id の先頭）ごとに、回した数と全部の数と、回した run の計算にかかった秒（meta.json の elapsed）の和。 */
export function rerunCost(found: ExperimentStatus, index: IndexEntry[]): Rerun {
  const ids = new Set<string>();
  for (const m of found.models) [m.run.id, ...m.parts.map(p => p.id)].forEach(id => ids.add(id));
  for (const s of found.series) for (const p of s.points) ids.add(p.run.id);
  for (const p of found.pairs) for (const q of p.points) ids.add(q.run.id);
  for (const b of found.benches) ids.add(b.run.id);
  const places: Rerun['places'] = {
    parts: { done: 0, total: 0 },
    models: { done: 0, total: 0 },
    inputs: { done: 0, total: 0 },
    bench: { done: 0, total: 0 },
  };
  const elapsed = new Map(index.map(r => [r.id, r.elapsed]));
  let seconds = 0;
  for (const id of ids) {
    const place = places[id.split('/')[0] as RunKind];
    place.total += 1;
    const spent = elapsed.get(id);
    if (spent === undefined) continue;
    seconds += spent;
    place.done += 1;
  }
  return { seconds, places };
}

/** 実験のモデルが使う学習器（モデルの宣言の順に、重ねずに）。 */
function learnedOf(plan: PlanEntry, found: ExperimentStatus): NamedRun[] {
  const parts: NamedRun[] = [];
  for (const m of plan.models) {
    const built = found.models.find(f => f.model === m.name);
    if (!built) continue;
    for (const p of built.parts) if (!parts.some(q => q.name === p.name)) parts.push({ name: p.name, state: p.state });
  }
  return parts;
}

/** 実験 1 つの設定と、回す組の状態。並びは宣言の順。 */
export function experiment(runs: string, id: string): ExperimentView {
  const all = plans();
  const plan = planOf(all, id);
  const found = experimentStatus(runs, id);
  const pairs: ExperimentView['pairs'] = [];
  for (const p of plan.pairs) {
    const run = found.pairs.find(q => q.series === p.series && q.model === p.model);
    if (run) pairs.push({ input: p.series, model: p.model, state: run.state });
  }
  return {
    id,
    description: plan.description,
    declared: plan.declared,
    inputs: Object.keys(plan.series),
    models: plan.models.map(m => {
      const built = found.models.find(f => f.model === m.name)!;
      return { name: m.name, train: built.train?.name ?? null, parts: built.parts.map(p => p.name), groups: m.config.groups.map(g => g.gates) };
    }),
    parts: learnedOf(plan, found),
    pairs,
    benches: plan.benches.map(b => {
      const run = found.benches.find(f => f.bench === b.name)!;
      return { name: b.name, state: run.state };
    }),
  };
}
