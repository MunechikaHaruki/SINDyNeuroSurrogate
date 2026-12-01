// svx の report prior-work の、群分けを選んで縮約と比べる図（comparison.svelte）が共有する状態。群分けの選び方・入力・積分の結果を一つ持ち、図（群分け・入力・軌道・比較）が同じものを読む。
// 計算は隣の traub.ts。図はページが図ごとに描くので、状態をここに一つだけ置いて、図の間でそろえる。
import {
  checkTrajectory,
  duration,
  equilibria,
  equivalentPotential,
  groupCriteria,
  groupLayout,
  initial,
  psiPartitions,
  readFull,
  readSample,
  rmse,
  simulate,
  type Alpha0Mode,
  type Config,
  type GateName,
  type Grouping,
  type GroupCheck,
  type Partition,
  type Sample,
  type Verdict,
} from './traub.ts';

export type Point = { x: number; y: number };
export type Trace = { label: string; points: Point[]; dashed?: boolean };
export type Variable = 'V' | GateName;
export type Quantity = 'v' | 'q' | 'chi';
export { duration };

/** 選べる、電位だけで動く 6 ゲート。s,r は Ca 系と一緒に残すので選べない。 */
export const PANEL_GATES: GateName[] = ['m', 'h', 'n', 'a', 'b', 'c'];
/** φ 群に入れられるゲート。感度が負で、静止電位で式(11)が小さいもの（b は式(11)で外れる）。 */
export const PHI_CANDIDATES: GateName[] = ['m'];
export const ALPHA0_OPTIONS: { value: Alpha0Mode; label: string }[] = [
  { value: 'one', label: '1 と置く（φ 群は速いゲートだけ）' },
  { value: 'solve', label: 'Kepler 式(9)を解く' },
];
/** I₀ = 0 の安定な平衡点（静止電位）。式(10)はここでだけ読む。 */
export const REST = equilibria(0)[0]!;
export const VERDICT_LABELS: Record<Verdict, string> = {
  ok: '満たす',
  noEquivalent: '等価電位なし（条件 1）',
  wrongSign: '符号が合わない（条件 2）',
  noWeight: '感度がすべて 0',
};

/** 組み分けを「ψ{h,n}、ψ{a,c}、b」の形に書く。 */
export const partitionLabel = (p: Partition) =>
  p.blocks.map(block => (block.length === 1 ? block[0] : `ψ{${block.join(',')}}`)).join('、');

/** 群分けを「Φ{m}、ψ{h,n}、ψ{a,c}、b」の形に書く。 */
export function groupingLabel(grouping: Grouping): string {
  const parts: string[] = [];
  if (grouping.phi.length > 0) parts.push(`Φ{${grouping.phi.join(',')}}`);
  for (const group of groupLayout(grouping))
    if (PANEL_GATES.includes(group[0]!)) parts.push(group.length === 1 ? group[0]! : `ψ{${group.join(',')}}`);
  if (grouping.phi.length > 0) parts.push(grouping.alpha0 === 'solve' ? 'α₀ は式(9)' : 'α₀ = 1');
  return parts.join('、');
}
/** 6 ゲートが縮約後に何本の変数になるか。 */
export const variableCount = (grouping: Grouping) =>
  groupLayout(grouping).filter(group => PANEL_GATES.includes(group[0]!)).length;

/** 判定ごとの時間を「満たす 500.1 ms、…」の形に並べる。0 ms の判定は省く。 */
export function verdictSummary(durations: Record<Verdict, number>): string {
  return (Object.keys(VERDICT_LABELS) as Verdict[])
    .filter(v => durations[v] > 0)
    .map(v => `${VERDICT_LABELS[v]} ${durations[v].toFixed(1)} ms`)
    .join('、');
}
/** 満たさない判定ごとに、最初に起きた時刻（ms）。 */
export function firstFailures(samples: Sample[], checks: GroupCheck[]): string {
  const parts: string[] = [];
  for (const verdict of Object.keys(VERDICT_LABELS) as Verdict[]) {
    if (verdict === 'ok') continue;
    const j = checks.findIndex(c => c.verdict === verdict);
    if (j >= 0) parts.push(`${VERDICT_LABELS[verdict]}：t = ${samples[j]!.time.toFixed(1)} ms`);
  }
  return parts.join('、');
}

const pause = () => new Promise(resolve => setTimeout(resolve, 0));

/** 図が共有する状態。 */
class Comparison {
  phiChosen = $state<GateName[]>(['m']);
  alpha0 = $state<Alpha0Mode>('one');
  /** 式(10)の左辺の目安。Kepler は値を定めていない。 */
  epsilon = $state(0.6);
  /** 既定は ψ{h,n}、ψ{a,c}、b 単独。 */
  partitionKey = $state('h,n|a,c|b');
  shown = $state<Variable[]>(['h', 'n']);
  mean = $state(5);
  amplitude = $state(5);
  windowStart = $state(0);
  windowLength = $state(100);
  busy = $state(false);
  error = $state('');
  /** 積分の結果。丸ごと入れ替えるだけなので raw で持つ（5000 点の標本を深い proxy にしない）。 */
  result = $state.raw<{ config: Config; grouping: Grouping; full: Sample[]; reduced: Sample[]; tolerance: number }>();
  /** 結果の標本を 11 状態の形で一度だけ読んだもの。図と RMSE はこれを読む。 */
  read = $derived(
    this.result
      ? {
          full: this.result.full.map(s => readFull(s.state)),
          reduced: this.result.reduced.map(s => readSample(s, this.result!.grouping)),
        }
      : undefined,
  );
  #started = false;

  psiGates = $derived(PANEL_GATES.filter(name => !this.phiChosen.includes(name)));
  /** ε 以下の組み分け。式(10)の小さい順、同じなら変数の少ない順。 */
  validPartitions = $derived(
    psiPartitions(this.psiGates, REST)
      .filter(p => p.worst <= this.epsilon)
      .sort((x, y) => x.worst - y.worst || x.blocks.length - y.blocks.length),
  );
  /** 選んだ組み分け。ε を超えたら一覧の先頭。 */
  partition = $derived(this.validPartitions.find(p => p.key === this.partitionKey) ?? this.validPartitions[0]!);
  grouping = $derived<Grouping>({
    phi: PANEL_GATES.filter(name => this.phiChosen.includes(name)),
    psi: this.partition.blocks.filter(block => block.length >= 2),
    alpha0: this.alpha0,
  });
  /** 2 つ以上のゲートが入った ψ 群ごとの、静止電位での式(10)の左辺。 */
  psiChecks = $derived(this.grouping.psi.map(names => ({ names, ...groupCriteria(names, REST) })));
  domain = $derived<[number, number]>([this.windowStart, Math.min(duration, this.windowStart + this.windowLength)]);
  pending = $derived(
    !!this.result &&
      (this.mean !== this.result.config.mean ||
        this.amplitude !== this.result.config.amplitude ||
        groupingLabel(this.grouping) !== groupingLabel(this.result.grouping)),
  );
  /** 選んだゲートを PANEL_GATES の並びにそろえる。 */
  gates = $derived(PANEL_GATES.filter(name => this.shown.includes(name)));
  withVoltage = $derived(this.shown.includes('V'));
  /** 6 ゲートの等価電位。逆関数を二分法で解くので、結果が変わったときだけ計算する。 */
  equivalents = $derived(
    this.result
      ? Object.fromEntries(
          PANEL_GATES.map(name => [
            name,
            this.result!.full.map((s, i) => ({ x: s.time, y: equivalentPotential(name, this.read!.full[i]!.gates[name]) })),
          ]),
        )
      : undefined,
  );
  /** V を選べば膜電位側（φ）、選ばなければ回復側（ψ）として判定する。 */
  groupCheck = $derived(
    this.result && (this.withVoltage ? this.gates.length >= 1 : this.gates.length >= 2)
      ? checkTrajectory(this.gates, this.result.full, this.withVoltage)
      : undefined,
  );

  /** 最初の図が出たときに一度だけ積分する。 */
  start(): void {
    if (this.#started) return;
    this.#started = true;
    void this.run();
  }
  /** 今の入力と群分けで、元モデルと縮約を積分する。 */
  async run(tolerance = 1e-7): Promise<void> {
    if (this.busy) return;
    const config = { mean: this.mean, amplitude: this.amplitude };
    const chosen = $state.snapshot(this.grouping) as Grouping;
    this.busy = true;
    this.error = '';
    await pause();
    try {
      const full = simulate(config, undefined, tolerance);
      await pause();
      const reduced = simulate(config, chosen, tolerance);
      this.result = { config, grouping: chosen, full, reduced, tolerance };
    } catch (e) {
      this.result = undefined;
      this.error = e instanceof Error ? e.message : String(e);
    } finally {
      this.busy = false;
    }
  }

  /** 図1：選んだゲートの値。 */
  gateTraces(): Trace[] {
    return this.gates.map(name => ({
      label: name,
      points: this.result!.full.map((s, i) => ({ x: s.time, y: this.read!.full[i]!.gates[name] })),
    }));
  }
  /** 図2：選んだゲートの等価電位。V を選んでいれば最後に足す。 */
  equivalentTraces(): Trace[] {
    const list: Trace[] = this.gates.map(name => ({ label: `v_${name}`, points: this.equivalents![name]! }));
    if (this.withVoltage)
      list.push({ label: 'V', points: this.result!.full.map((s, i) => ({ x: s.time, y: this.read!.full[i]!.v })) });
    return list;
  }
  /** 軌道の上の重み α_i（ψ 群）か感度 D_μ（φ 群）を、ゲートごとに 1 本。 */
  groupTraces(): Trace[] {
    const voltage = this.withVoltage;
    const checks = this.groupCheck!.checks;
    return this.gates.map((name, i) => ({
      label: voltage ? `D・${name}` : `α・${name}`,
      points: checks.map((c, j) => ({ x: this.result!.full[j]!.time, y: (voltage ? c.sensitivities : c.weights)[i]! })),
    }));
  }
  /** 元モデル（full）か縮約（reduced）の、11 状態の形に読んだ標本から量の列を取り出す。 */
  #values(side: 'full' | 'reduced', q: Quantity): number[] {
    return this.read![side].map(state => state[q]);
  }
  /** 元モデルと縮約の、同じ量の RMSE。 */
  difference(q: Quantity): number {
    return rmse(this.#values('full', q), this.#values('reduced', q));
  }
  /** 同じ量を 11 状態（実線）と縮約（破線）で重ねる。 */
  traces(q: Quantity): Trace[] {
    const r = this.result!;
    const a = this.#values('full', q);
    const b = this.#values('reduced', q);
    return [
      { label: '元モデル・11状態（実線）', points: a.map((y, i) => ({ x: r.full[i]!.time, y })) },
      {
        label: `縮約・${initial(r.grouping).length}状態（破線）`,
        dashed: true,
        points: b.map((y, i) => ({ x: r.reduced[i]!.time, y })),
      },
    ];
  }
}

export const comparison = new Comparison();
