// svx の report prior-work の、Traub で KAM を試す図（comparison.svelte）が共有する状態。群分けの選び方・入力・積分の結果を一つ持ち、
// 群分けの図と比べる図が同じものを読む。計算は隣の traub.ts。
import {
  coincidence,
  duration,
  equilibria,
  groupLayout,
  initial,
  psiPartitions,
  simulate,
  spikes,
  type Alpha0Mode,
  type Config,
  type GateName,
  type Grouping,
  type Partition,
  type Sample,
} from './traub.ts';

export { duration };
export type Point = { x: number; y: number };
export type Trace = { label: string; points: Point[]; dashed?: boolean };

/** 選べる、電位だけで動く 6 ゲート。s,r は Ca 系と一緒に残すので選べない。 */
export const PANEL_GATES: GateName[] = ['m', 'h', 'n', 'a', 'b', 'c'];
/** φ 群に入れられるゲート。感度が負で、静止電位で式(11)が小さいもの（b は式(11)で外れる）。 */
export const PHI_CANDIDATES: GateName[] = ['m'];
export const ALPHA0_OPTIONS: { value: Alpha0Mode; label: string }[] = [
  { value: 'one', label: '1 と置く（φ 群は速いゲートだけ）' },
  { value: 'solve', label: 'Kepler 式(9)を解く' },
];
/** 一致率 Γ の許容幅 Δ（ms）。研究の実験の物差し（宣言の measures.json の coincidence_window）と同じ値。 */
export const DELTA = 2;
/** I₀ = 0 の安定な平衡点（静止電位）。式(10)はここでだけ読む。 */
export const REST = equilibria(0)[0]!;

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

const pause = () => new Promise(resolve => setTimeout(resolve, 0));

/** 図が共有する状態。 */
class Comparison {
  phiChosen = $state<GateName[]>(['m']);
  alpha0 = $state<Alpha0Mode>('one');
  /** 式(10)の左辺の目安。Kepler は値を定めていない。 */
  epsilon = $state(0.6);
  /** 既定は ψ{h,n}、ψ{a,c}、b 単独。 */
  partitionKey = $state('h,n|a,c|b');
  mean = $state(5);
  amplitude = $state(5);
  windowStart = $state(0);
  windowLength = $state(100);
  busy = $state(false);
  error = $state('');
  /** 積分の結果。丸ごと入れ替えるだけなので raw で持つ（5000 点の標本を深い proxy にしない）。 */
  result = $state.raw<{ config: Config; grouping: Grouping; full: Sample[]; reduced: Sample[] }>();
  /** 結果の発火の時刻と一致率。結果が変わったときだけ数える。 */
  score = $derived(
    this.result
      ? (() => {
          const originalTimes = spikes(this.result.full);
          const modelTimes = spikes(this.result.reduced);
          return { originalTimes, modelTimes, ...coincidence(originalTimes, modelTimes, duration, DELTA) };
        })()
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
  domain = $derived<[number, number]>([this.windowStart, Math.min(duration, this.windowStart + this.windowLength)]);
  pending = $derived(
    !!this.result &&
      (this.mean !== this.result.config.mean ||
        this.amplitude !== this.result.config.amplitude ||
        groupingLabel(this.grouping) !== groupingLabel(this.result.grouping)),
  );

  /** 最初の図が出たときに一度だけ積分する。 */
  start(): void {
    if (this.#started) return;
    this.#started = true;
    void this.run();
  }
  /** 今の入力と群分けで、元モデルと縮約を積分する。 */
  async run(): Promise<void> {
    if (this.busy) return;
    const config = { mean: this.mean, amplitude: this.amplitude };
    const chosen = $state.snapshot(this.grouping) as Grouping;
    this.busy = true;
    this.error = '';
    await pause();
    try {
      const full = simulate(config);
      await pause();
      const reduced = simulate(config, chosen);
      this.result = { config, grouping: chosen, full, reduced };
    } catch (e) {
      this.result = undefined;
      this.error = e instanceof Error ? e.message : String(e);
    } finally {
      this.busy = false;
    }
  }

  /** 膜電位を元モデル（実線）と縮約（破線）で重ねる。縮約の状態の先頭は φ で、縮約後の膜電位である。 */
  voltageTraces(): Trace[] {
    const r = this.result!;
    return [
      { label: '元モデル・11状態（実線）', points: r.full.map(s => ({ x: s.time, y: s.state[0]! })) },
      {
        label: `縮約・${initial(r.grouping).length}状態（破線）`,
        dashed: true,
        points: r.reduced.map(s => ({ x: s.time, y: s.state[0]! })),
      },
    ];
  }
}

export const comparison = new Comparison();
