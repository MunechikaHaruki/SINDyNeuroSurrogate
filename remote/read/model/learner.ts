// model の口の学習器 1 本の組み立て。モデル 1 本の run（runs/models/<モデル>/）の組み立てと演算の回数と、その学習器 1 本。
// 読むのはモデルの run と、モデルが組んだ学習器の run（runs/parts/<学習器>/）と、学習器の spec が指す学習の入力の元のモデルの run（inputs/<spec.input>/original/。学習しない KAM は持たない）だけ。
// 学習器の欄は学習器の run の置き場に 1 つずつ対応する：組み立て（spec.json）と学習データ（学習の入力の元のモデルの spec.json と、学習に使った区画）、ゲートの空間（compressor/decode.json の曲線、学習データの軌道、AE は compressor/plane.json の encoder の格子）、圧縮器と右辺に固有の中身
// （compressor/own.json・rhs/own.json）、右辺の格子（rhs/field.json）。学習データの上の作り直しと z の時系列は、学習の系列の入力の答え（inputs.ts）が返す。
import { gateCurvesOf } from '../lib/physics.ts';
import type { Line, Window } from '../../../shared/api/common.ts';
import type { CompressorOwn, GateSpace, Learner, LearnerIo, RhsField, RhsOwn, SindyEquation, Training, TrainingSet } from '../../../shared/api/model.ts';
import { type CompressorJson, type DecodeJson, type FieldJson,
  type FitJson, type PlaneJson, RUN, type RhsJson, type WaveMeta, compArray, internalArray } from '../../../shared/runs.ts';
import type { Spec } from '../../../shared/spec.ts';
import { experimentStatus } from '../../run/status.ts';
import { type Context, learnedRun } from '../lib/context.ts';
import { arrayLine, line, spanOf, strided, wavesOf } from '../lib/waves.ts';

export type PartSpec = Extract<Spec, { kind: 'part' }>;

/** 学習器 1 本の頼み方。part は宣言の名前、comps と window は学習データの軌道を描く区画と時間の範囲（ModelRequest と同じ）。 */
export type LearnerRequest = { experiment: string; part: string; comps?: string[]; window?: Window };

/** 群の潜在の名前（群の名前で修飾し z1 から。h+n.z1）。 */
export function latentNames(spec: PartSpec): string[] {
  const label = spec.group.gates.map(gate => gate.toLowerCase()).join('+');
  return Array.from({ length: spec.group.d }, (_, i) => `${label}.z${i + 1}`);
}

/** ゲートの空間の学習データの軌道と、その区画と時間の範囲。 */
export type Trail = Learner['trail'] & { points: GateSpace['data']; dataset: TrainingSet };

/** 学習器が学習した入力（学習の系列）の、実験の中の名前。学習しない KAM は null。 */
export function trainName(runs: string, experiment: string, run: string): string | null {
  const model = experimentStatus(runs, experiment).models.find(m => m.parts.some(p => p.id === run));
  if (!model) throw new Error(`${experiment} に ${run} を使うモデルが無い`);
  return model.train?.name ?? null;
}

/** 設定の値の並び（{ threshold: 0.1 } → threshold 0.1）。 */
export function params(values: Record<string, unknown>): string[] {
  return Object.entries(values).map(
    ([key, value]) => `${key} ${typeof value === 'object' ? JSON.stringify(value) : String(value)}`,
  );
}

/** 組み立ての表（spec.json）。cell type（区画の型）・形・群のゲート・圧縮器・潜在・右辺。 */
export function setupOf(spec: PartSpec): Learner['setup'] {
  const { group } = spec;
  return [
    { label: 'cell type', value: spec.cell },
    { label: '形', value: spec.form },
    { label: '群のゲート', value: group.gates.join('・') },
    { label: '圧縮器', value: [group.compressor, ...params(group.compressor_params)].join('・') },
    { label: '潜在', value: `${latentNames(spec).join('・')}（${group.d} 次元）` },
    { label: '右辺', value: group.rhs },
  ];
}

/** 学習器の入出力の列。hybrid は右辺が z を状態に V を与えられて dz/dt を当て、膜電位も同定する形（sindy）は [V, z] を状態に隣からの電流を与えられる。 */
export function ioOf(spec: PartSpec): LearnerIo {
  const z = latentNames(spec);
  const state = spec.form === 'sindy' ? ['V', ...z] : z;
  return {
    compressor: { from: spec.group.gates.map(gate => gate.toLowerCase()), to: z },
    rhs: { state, given: spec.form === 'sindy' ? ['I_internal'] : ['V'], target: state.map(name => `d${name}/dt`) },
  };
}

/** 学習データの中身。学習の入力の元のモデルの spec.json と、学習に使った区画（学習器の run の書き出しの区画）から。 */
export function trainingOf(ctx: Context, spec: PartSpec, data: string, trail: Trail): Training {
  const sim = ctx.files.json<Spec>(data, RUN.spec);
  if (sim.kind !== 'sim') throw new Error(`${data} は入力の run でない`);
  const input = sim.input.spec;
  return {
    run: data,
    target: input.target,
    current: input.current_type,
    params: params(input.current_params),
    stim: input.stim ?? 'soma',
    dt: input.dt,
    duration: trail.duration,
    comps: trail.comps,
    chosen: (spec.train_comp ?? null) !== null,
  };
}

/** sympy の LaTeX のレート関数 1 つ（α_{n traub}(V)）。 */
export const RATE_CALL = String.raw`\\(?:alpha|beta)_\{[^}]*\}\{\\left\(V \\right\)\}`;

/** 項の中のレートの因子。レートの和の括弧（(α_n + β_n)(V)）か、レート関数 1 つ。 */
export const RATE = new RegExp(String.raw`\\left\(${RATE_CALL}(?: \+ ${RATE_CALL})+\\right\)|${RATE_CALL}`);

/** 項の LaTeX を、レートの因子（無ければ空）と残りの単項（無ければ 1）に分ける。 */
export function factorOf(feature: string): { rate: string; monomial: string } {
  const rate = feature.match(RATE)?.[0] ?? '';
  const monomial = feature.replace(rate, '').replace(/\s+/g, ' ').trim();
  return { rate, monomial: monomial || '1' };
}

/** SINDy の右辺を、対象ごとに、レートの因子ごとの項の並びにする。因子は項ライブラリに現れる順で、因子の無い項は最後。 */
export function equationsOf(sindy: { targets: string[]; features: string[]; xi: number[][] }): SindyEquation[] {
  const factors = sindy.features.map(factorOf);
  const rates = [...new Set(factors.map(f => f.rate))].sort((a, b) => Number(a === '') - Number(b === ''));
  return sindy.targets.map((target, t) => ({
    target,
    groups: rates.map(rate => ({
      rate,
      terms: factors.flatMap((f, i) => (f.rate === rate ? [{ monomial: f.monomial, xi: sindy.xi[t][i] }] : [])),
    })),
  }));
}

/** ゲートの空間の軌道に出す点の数の上限（区画ごと）。 */
export const SPACE_POINTS = 6000;

/** 圧縮の軸（compressor/decode.json）を、潜在の軸ごとのゲートの空間の点の並びにする。z の増える順。 */
export function axesOf(decode: DecodeJson): GateSpace['axes'] {
  return decode.axes.map(axis => ({
    latent: axis.latent,
    points: axis.z.map((_, j) => decode.gates.map((_, i) => axis.gates[i][j])),
    z: axis.z,
  }));
}

/** 右辺の 1 列（V を固定した z の並びの値 f）の、安定な 0（z の増える向きに正から負へ横切る所）の z と、そこでの傾き ∂f/∂z。
 * 安定な 0 が 2 つ以上あれば、前の列の z（near）に近いもの。無ければ null。 */
export function stableRoot(
  z: number[],
  f: (number | null)[],
  near: number | null,
): { z: number; slope: number } | null {
  let best: { z: number; slope: number } | null = null;
  for (let i = 0; i + 1 < z.length; i++) {
    const a = f[i];
    const b = f[i + 1];
    if (a === null || b === null || !(a > 0 && b <= 0)) continue;
    const root = z[i] + (a / (a - b)) * (z[i + 1] - z[i]);
    const slope = (b - a) / (z[i + 1] - z[i]);
    if (best === null || (near !== null && Math.abs(root - near) < Math.abs(best.z - near))) best = { z: root, slope };
  }
  return best;
}

/** 右辺の格子（z の行 × V の列）から、V ごとの z∞(V) と τ(V) = −1/(∂f/∂z) の線を求める。安定な 0 の無い V は飛ばす。 */
export function steadyOf(
  v: number[],
  z: number[],
  grid: (number | null)[][],
  label: string,
): { steady: Line; tau: Line } {
  const steady: Line = { label, points: [] };
  const tau: Line = { label, points: [] };
  let near: number | null = null;
  for (let col = 0; col < v.length; col++) {
    const root = stableRoot(
      z,
      grid.map(row => row[col]),
      near,
    );
    if (root === null) continue;
    near = root.z;
    steady.points.push({ x: v[col], y: root.z });
    if (root.slope < 0) tau.points.push({ x: v[col], y: -1 / root.slope });
  }
  return { steady, tau };
}

/** decode の曲線（z の増える順）の上で、潜在の値 z に対応するゲートの値を線形に補う。曲線の外なら null。 */
export function decodeAt(axis: DecodeJson['axes'][number], gate: number, z: number): number | null {
  const zs = axis.z;
  for (let i = 0; i + 1 < zs.length; i++) {
    if (z < zs[i] || z > zs[i + 1]) continue;
    const t = zs[i + 1] === zs[i] ? 0 : (z - zs[i]) / (zs[i + 1] - zs[i]);
    return axis.gates[gate][i] + t * (axis.gates[gate][i + 1] - axis.gates[gate][i]);
  }
  return null;
}

/** 右辺の格子（rhs/field.json）に、群のゲートごとの元のゲートとの比べを添える。無ければ（膜電位も同定する形）null。
 * 学習器の z∞(V) と τ(V) を右辺の格子から求め、z∞ を decode の曲線でゲートに戻す。元のゲートの x̄(V) と τ(V) は区画の型の式から（physics.ts）。 */
export function fieldOf(field: FieldJson | null, decode: DecodeJson, cell: string): RhsField | null {
  if (!field) return null;
  const latents = field.latents.map(({ latent, z, learned, original }) => ({ latent, z, learned, original }));
  if (field.latents.length !== 1 || decode.axes.length !== 1) return { V: field.V, latents, gates: null };
  const [entry] = field.latents;
  const [axis] = decode.axes;
  const learned = steadyOf(field.V, entry.z, entry.learned, '学習器');
  const curves = gateCurvesOf(cell, decode.gates, field.V);
  const gates = decode.gates.map((gate, j) => {
    const own = curves[j];
    const rebuilt = learned.steady.points.flatMap(p => {
      const y = decodeAt(axis, j, p.y);
      return y === null ? [] : [{ x: p.x, y }];
    });
    return {
      gate,
      steady: [
        { label: '元のゲート', points: own ? field.V.map((x, i) => ({ x, y: own.steady[i] })) : [] },
        { label: '学習器', points: rebuilt },
      ],
      tau: [
        { label: '元のゲート', points: own ? field.V.map((x, i) => ({ x, y: own.tau[i] })) : [] },
        { label: '学習器', points: learned.tau.points },
      ],
    };
  });
  return { V: field.V, latents, gates };
}

/** run の中の .json の文字を読む。無ければ null。 */
export function jsonOrNull<T>(text: string | null): T | null {
  return text === null ? null : (JSON.parse(text) as T);
}

/** encoder の等高線の格子（compressor/plane.json）。ゲートの名前を群のゲートの中の位置にする。無ければ（PCA）空。 */
export function levelsOf(plane: PlaneJson | null, gates: string[]): GateSpace['levels'] {
  if (!plane) return [];
  return plane.planes.map(p => ({
    x: gates.indexOf(p.x),
    y: gates.indexOf(p.y),
    xs: p.xs,
    ys: p.ys,
    latents: p.latents,
  }));
}

/** 圧縮器に固有の中身（compressor/own.json）。PCA は保持した成分の寄与率の和も添える。 */
export function compressorOf(own: CompressorJson): CompressorOwn {
  if (own.kind === 'pca')
    return {
      kind: 'pca',
      ratios: own.explained_variance_ratio,
      kept: own.n_components,
      explained: own.explained_variance_ratio.slice(0, own.n_components).reduce((a, b) => a + b, 0),
      components: own.components,
      mean: own.mean,
    };
  return own;
}

/** 右辺に固有の中身（rhs/own.json）。SINDy と閉包は項を式にまとめ、項ライブラリとほかの設定は spec から。 */
export function rhsOf(spec: PartSpec, own: RhsJson): RhsOwn {
  if (own.kind !== 'sindy' && own.kind !== 'closure') return own;
  const { library_specs: library, ...rest } = spec.group.rhs_params;
  let nnz = 0;
  for (const row of own.xi) for (const v of row) if (v !== 0) nnz += 1;
  const common = {
    library: (library ?? []).map(l => (l.gates ? `${l.type}（${l.gates}）` : l.type)),
    settings: params(rest),
    nnz,
    size: own.xi.length * own.features.length,
    equations: equationsOf(own),
  };
  return own.kind === 'closure' ? { kind: 'closure', ...common, losses: own.losses } : { kind: 'sindy', ...common };
}

/** PCA の encoder（compress.py の encode：z = (g − mean)·componentsᵀ）を、群のゲートの列に当てた潜在の列。 */
export function pcaLatents(gates: Float64Array[], components: number[][], mean: number[]): Float64Array[] {
  const latents: Float64Array[] = [];
  for (const axis of components) {
    const z = new Float64Array(gates[0]?.length ?? 0);
    for (let g = 0; g < gates.length; g++) {
      const weight = axis[g];
      const center = mean[g];
      for (let i = 0; i < z.length; i++) z[i] += weight * (gates[g][i] - center);
    }
    latents.push(z);
  }
  return latents;
}

/** PCA の decoder（compress.py の decode：g = mean + z·components）。潜在の列から群のゲートの列へ戻す。 */
export function pcaRebuilt(latents: Float64Array[], components: number[][], mean: number[]): Float64Array[] {
  const gates: Float64Array[] = [];
  for (let g = 0; g < mean.length; g++) {
    const x = new Float64Array(latents[0]?.length ?? 0).fill(mean[g]);
    for (let k = 0; k < latents.length; k++) {
      const weight = components[k][g];
      for (let i = 0; i < x.length; i++) x[i] += weight * latents[k][i];
    }
    gates.push(x);
  }
  return gates;
}

/** pysindy の既定の微分（FiniteDifference の 2 次）。中は中心差分、両端は 2 次の片側差分。SINDy の右辺はこれを当てる。 */
export function finiteDifference(x: Float64Array, dt: number): Float64Array {
  const n = x.length;
  const dx = new Float64Array(n);
  if (n < 3) return dx;
  for (let i = 1; i < n - 1; i++) dx[i] = (x[i + 1] - x[i - 1]) / (2 * dt);
  dx[0] = (-3 * x[0] + 4 * x[1] - x[2]) / (2 * dt);
  dx[n - 1] = (3 * x[n - 1] - 4 * x[n - 2] + x[n - 3]) / (2 * dt);
  return dx;
}

/** ゲートの空間の学習データの軌道。学習の入力の元のモデルの run の目録 meta の上で、区画 comps（省けば学習した最初の区画。学習した区画は学習器の run の fit/ の区画）の時間の範囲の点を間引いて返す。 */
export function trailOf(
  ctx: Context,
  request: LearnerRequest,
  run: string,
  data: string,
  meta: WaveMeta,
  gates: string[],
  pca: { components: number[][]; mean: number[] } | null = null,
): Trail {
  // fit/ の下は区画の名前。並びは区画の番号の順
  const order = (name: string) => meta.names?.[name] ?? Number.POSITIVE_INFINITY;
  const comps = ctx.files.json<FitJson>(run, RUN.fit).comps.sort((a, b) => order(a) - order(b));
  const shown = request.comps ?? comps.slice(0, 1);
  const duration = meta.n[0] * meta.dt;
  const span = spanOf(meta, request.window, duration);
  const idOf = (name: string) => {
    const id = meta.names?.[name];
    if (id === undefined) throw new Error(`${data} に区画 ${name} が無い`);
    return id;
  };
  // 学習に使った列そのもの：描く区画の内部電流・膜電位・群のゲートの時系列（同じ区画と時間の範囲）
  const series = (label: string, ref: Parameters<typeof line>[1]) => ({ label, points: line(ctx.files, ref, span) });
  const tag = (base: string, name: string) => (shown.length > 1 ? `${base}（${name}）` : base);
  const dataset: TrainingSet = { current: [], voltage: [], gates: [], rebuilt: [], latent: [], slope: [] };
  for (const name of shown) {
    const id = idOf(name);
    if (meta.nodes?.includes(id)) dataset.current.push(series(tag('I_internal', name), internalArray(data, RUN.waves, meta, 0, id)));
    dataset.voltage.push(series(tag('V', name), compArray(data, RUN.waves, meta, 0, id, 'V')));
    for (const gate of gates) dataset.gates.push(series(tag(gate.toLowerCase(), name), compArray(data, RUN.waves, meta, 0, id, gate)));
    if (pca === null) continue;
    // PCA の前後と SINDy の教師：学習データ全体で z を作って微分し（区画の軌道をまたがない）、描く範囲だけを間引く
    const columns = gates.map(gate => ctx.files.column(compArray(data, RUN.waves, meta, 0, id, gate)));
    const latents = pcaLatents(columns, pca.components, pca.mean);
    const rebuilt = pcaRebuilt(latents, pca.components, pca.mean);
    gates.forEach((gate, g) => dataset.rebuilt.push({ label: tag(`${gate.toLowerCase()}（戻した）`, name), points: arrayLine(rebuilt[g], span) }));
    latents.forEach((z, k) => {
      dataset.latent.push({ label: tag(`z${k + 1}`, name), points: arrayLine(z, span) });
      dataset.slope.push({ label: tag(`dz${k + 1}/dt`, name), points: arrayLine(finiteDifference(z, meta.dt), span) });
    });
  }
  const from = Math.max(0, Math.ceil((span.start - span.t0) / span.dt));
  const to = Math.min(meta.n[0] - 1, Math.floor((span.end - span.t0) / span.dt));
  return {
    comps,
    shown,
    duration,
    window: [span.start, span.end],
    dataset,
    points: shown.map(name => ({
      label: name,
      points: strided(
        gates.map(gate => ctx.files.column(compArray(data, RUN.waves, meta, 0, idOf(name), gate))),
        from,
        to,
        SPACE_POINTS,
      ),
    })),
  };
}

/** 学習器 1 本の答え。置き場ごとに 1 欄。 */
export function learnerOf(ctx: Context, request: LearnerRequest): Learner {
  const run = learnedRun(ctx.runs, request.experiment, request.part);
  const spec = ctx.files.json<Spec>(run, RUN.spec);
  if (spec.kind !== 'part') throw new Error(`${run} は学習器の run でない`);
  const decode = ctx.files.json<DecodeJson>(run, RUN.decode);
  const own = ctx.files.json<CompressorJson>(run, RUN.compressor);
  // 学習しない KAM は学習データを持たないので、ゲートの空間に軌道を描かない
  const data = spec.input === undefined ? null : `inputs/${spec.input}/original`;
  const compressor = compressorOf(own);
  const pca = compressor.kind === 'pca' ? { components: compressor.components, mean: compressor.mean } : null;
  const trail = data === null ? null : trailOf(ctx, request, run, data, wavesOf(ctx, data), decode.gates, pca);
  return {
    run,
    label: spec.group.gates.map(gate => gate.toLowerCase()).join('+'),
    setup: setupOf(spec),
    latents: latentNames(spec),
    gates: decode.gates,
    train: trainName(ctx.runs, request.experiment, run),
    gateOrder: decode.order,
    space: {
      axes: axesOf(decode),
      data: trail?.points ?? [],
      levels: levelsOf(jsonOrNull<PlaneJson>(ctx.files.text(run, RUN.plane)), decode.gates),
    },
    field: fieldOf(jsonOrNull<FieldJson>(ctx.files.text(run, RUN.field)), decode, spec.cell),
    compressor,
    rhs: rhsOf(spec, ctx.files.json<RhsJson>(run, RUN.rhs_own)),
    trail: trail && { comps: trail.comps, shown: trail.shown, duration: trail.duration, window: trail.window },
    training: data === null || trail === null ? null : trainingOf(ctx, spec, data, trail),
    dataset: trail?.dataset ?? null,
    io: ioOf(spec),
  };
}
