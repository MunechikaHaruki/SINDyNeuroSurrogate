// 学習器のページ（parts.svelte）とモデルのページ（models.svelte）の書き方。学習器の式（右辺 ż と decoder x̂）と、それを組んだ置換系の 1 刻みの ODE（膜電位の式も）を LaTeX に組む。
// ほかに、PCA の encoder と decoder の数値入りの式、SINDy の学習した右辺。
// 学習データの上の時間の範囲の選び方（WIDTHS・windowOf）はモデルのページも使う。
import type { CompressorOwn, GateSpace, RhsOwn, SindyEquation } from '../../../shared/api.ts';

/** 項の表示。1 本の式の項はどれも同じ区画の型のものなので、下付きの区画の型の名前を落とす（sympy の α_{n traub} → α_{n}）。 */
export function featureTex(latex: string): string {
  return latex.replace(/_\{(\w+) \w+\}/g, '_{$1}');
}

/** 時間微分の LaTeX。下付きの付いた記号（z_{1}）は点を本体に付ける。 */
export function dotTex(latex: string): string {
  const m = latex.match(/^(\\?[A-Za-z]+)_\{(.+)\}$/);
  return m ? String.raw`\dot{${m[1]}}_{${m[2]}}` : String.raw`\dot{${latex}}`;
}

/** 係数の LaTeX。有効 3 桁、桁の大きいか小さい値は 10 の冪。 */
export function coefTex(value: number): string {
  const size = Math.abs(value);
  if (size >= 1000 || size < 0.01) {
    const [mantissa, exponent] = value.toExponential(2).split('e');
    return String.raw`${mantissa}\times 10^{${Number(exponent)}}`;
  }
  return value.toPrecision(3);
}

type Term = SindyEquation['groups'][number]['terms'][number];

/** 項 1 つの、符号を除いた LaTeX（係数と単項の積。単項 1 は書かない）。 */
function termTex({ monomial, xi }: Term): string {
  return [coefTex(Math.abs(xi)), monomial === '1' ? '' : monomial].filter(Boolean).join(String.raw`\,`);
}

/** 項の和の LaTeX。符号は項ごとに付け、先頭の正の符号は書かない。 */
function sumTex(terms: Term[]): string {
  return terms.map((t, i) => `${t.xi < 0 ? '-' : i > 0 ? '+' : ''}${termTex(t)}`).join(' ');
}

/** SINDy の右辺 1 本の式（aligned）。レートの因子ごとに 1 行で、項が 1 つでも「因子 (係数の和)」と書いて行どうしを比べやすくし、レートの無い項は最後の 1 行にまとめ、0 の係数は落とす。 */
export function equationTex(equation: SindyEquation): string {
  const lines: { sign: '+' | '-'; body: string }[] = [];
  for (const { rate, terms } of equation.groups) {
    const kept = terms.filter(t => t.xi !== 0);
    if (kept.length === 0) continue;
    const sign = kept[0].xi < 0 ? '-' : '+';
    if (rate === '') lines.push({ sign, body: sumTex([{ ...kept[0], xi: Math.abs(kept[0].xi) }, ...kept.slice(1)]) });
    else lines.push({ sign: '+', body: String.raw`${featureTex(rate)}\left(${sumTex(kept)}\right)` });
  }
  const left = dotTex(equation.target);
  if (lines.length === 0) return `${left} = 0`;
  const rows = lines.map((l, i) =>
    i === 0 ? `${left} &= ${l.sign === '-' ? '-' : ''}${l.body}` : String.raw`&\quad ${l.sign} ${l.body}`,
  );
  return String.raw`\begin{aligned}${rows.join(String.raw` \\ `)}\end{aligned}`;
}

/** 状態の記号に名前と違う字を当てるもの（Traub の Ca 濃度 XI は χ）。 */
const SYMBOLS: Record<string, string> = { XI: String.raw`\chi` };

/** ゲートの記号（SYMBOLS に無ければ、状態の名前を小文字に。1 文字でなければ立体）。 */
export function gateTex(gate: string): string {
  if (gate in SYMBOLS) return SYMBOLS[gate];
  const name = gate.toLowerCase();
  return name.length === 1 ? name : String.raw`\mathrm{${name}}`;
}

/** 係数を和の項として足す LaTeX（先頭なら符号だけ、続きなら + か -）。 */
function signed(value: number, body: string, first: boolean): string {
  const sign = value < 0 ? '-' : first ? '' : '+';
  return `${sign} ${coefTex(Math.abs(value))}${body ? String.raw`\,${body}` : ''}`.trim();
}

/** 圧縮器と右辺の種類の表示名。 */
export const KINDS: Record<string, string> = { pca: 'PCA', ae: 'AE', kam: 'KAM', sindy: 'SINDy', ude: 'UDE' };

/** 区画の型ごとの膜電位の式の右辺（aligned の行ごと）。状態は <名前> と書く。研究コードの区画の dv を写したもの。 */
const MEMBRANE: Record<string, string[]> = {
  hh: [
    String.raw`I_{\mathrm{ext}} - g_{L}(V - E_{L}) - g_{\mathrm{Na}}\, <M>^{3} <H>\,(V - E_{\mathrm{Na}}) - g_{K}\, <N>^{4}\,(V - E_{K})`,
  ],
  traub: [
    String.raw`I_{\mathrm{ext}} - g_{L}(V - E_{L}) - g_{\mathrm{Na}}\, <M>^{2} <H>\,(V - E_{\mathrm{Na}}) - g_{\mathrm{Ca}}\, <S>^{2} <R>\,(V - E_{\mathrm{Ca}})`,
    String.raw`- g_{\mathrm{DR}}\, <N>\,(V - E_{K}) - g_{A}\, <A> <B>\,(V - E_{K}) - g_{\mathrm{AHP}}\, <Q>\,(V - E_{K})`,
    String.raw`- g_{C}\, <C> \min(1, <XI>/250)\,(V - E_{K})`,
  ],
};

/** 膜電位の式の行（aligned）。置き換えたゲート（群のゲートと、膜電位へ吸収したゲート）に x̂ のハットを付ける。式を持たない区画の型は I_ion の 1 行。 */
export function membraneTex(cell: string, gates: string[]): string[] {
  const rows = MEMBRANE[cell];
  if (!rows) return [String.raw`C\,\dot{V} &= I_{\mathrm{ext}} - I_{\mathrm{ion}}(V, \hat{\mathbf{x}}, \ldots)`];
  const fill = (row: string) =>
    row.replace(/<([A-Z]+)>/g, (_, state: string) =>
      gates.includes(state) ? String.raw`\hat{${gateTex(state)}}` : gateTex(state),
    );
  return rows.map((row, i) => (i === 0 ? String.raw`C\,\dot{V} &= ${fill(row)}` : String.raw`&\quad ${fill(row)}`));
}

/** 学習器 1 本の、式を組むのに要るもの。gates は群のゲート、latents は潜在の数。 */
export type Learner = {
  compressor: CompressorOwn['kind'];
  rhs: RhsOwn['kind'];
  gates: string[];
  latents: number;
};

const tuple = (items: string[]) => (items.length === 1 ? items[0] : `(${items.join(', ')})`);
const aligned = (rows: string[]) => String.raw`\begin{aligned}${rows.join(String.raw` \\ `)}\end{aligned}`;

/**
 * 学習器 1 本の行（aligned）：潜在の微分（SINDy は Ξ Θ、UDE は NN、KAM はその式）と、decoder で作り直す群のゲート
 * （KAM は定常値の曲線、ほかは PCA_dec のような名前）。group はモデルに並べるときの群の番号で、潜在に下付きで付ける。
 */
export function learnerRows({ compressor, rhs, gates, latents }: Learner, group?: number): string[] {
  const kam = compressor === 'kam';
  const base = kam ? String.raw`\psi` : latents === 1 ? 'z' : String.raw`\mathbf{z}`;
  const sub = group === undefined ? (kam || latents > 1 ? '' : '1') : String(group);
  const at = (body: string) => (sub ? `${body}_{${sub}}` : body);
  const z = at(base);
  const zDot = at(String.raw`\dot{${base}}`);
  const members = gates.map(gateTex).join(', ');
  const right: Record<Learner['rhs'], string> = {
    sindy: group === undefined ? String.raw`\Xi\,\Theta(${z}, V)` : String.raw`\Xi_{${group}}\,\Theta(${z}, V)`,
    ude: String.raw`\mathrm{NN}(${z}, V)`,
    kam: String.raw`\sum_{i \in \{${members}\}} \alpha_i\,\frac{k_i(V)\,[\bar{x}_i(V) - \bar{x}_i(${z})]}{\bar{x}_i'(${z})}`,
  };
  const hats = tuple(gates.map(g => String.raw`\hat{${gateTex(g)}}`));
  const decoder = kam
    ? tuple(gates.map(g => String.raw`\bar{${gateTex(g)}}(${z})`))
    : String.raw`\mathrm{${KINDS[compressor] ?? compressor}\_dec}(${z})`;
  return [String.raw`${zDot} &= ${right[rhs]}`, String.raw`${hats} &= ${decoder}`];
}

/** 学習器 1 本の式（aligned）。学習器のページの組み立てに出す。 */
export function partTex(learner: Learner): string {
  return aligned(learnerRows(learner));
}

/**
 * 置換系の 1 刻みの ODE（aligned）。学習器の行を群の順に並べ（潜在に群の番号）、膜電位へ吸収したゲート absorbed を
 * 定常値 x̄(V) で置き、区画の型 cell の膜電位の式を電流ごとに書き下す（置き換えたゲートは x̂）。
 */
export function modelTex(learners: Learner[], absorbed: string[], cell: string): string {
  const rows = learners.flatMap((l, k) => learnerRows(l, k + 1));
  if (absorbed.length > 0)
    rows.push(
      String.raw`${tuple(absorbed.map(g => String.raw`\hat{${gateTex(g)}}`))} &= ${tuple(absorbed.map(g => String.raw`\bar{${gateTex(g)}}(V)`))}`,
    );
  return aligned([...rows, ...membraneTex(cell, [...learners.flatMap(l => l.gates), ...absorbed])]);
}

/** PCA の encoder と decoder の数値入りの式（aligned）。encoder は潜在ごとに z_k = Σ_i W_ki (x_i − μ_i)、decoder はゲートごとに x̂_i = μ_i + Σ_k W_ki z_k。0 の重みは落とす。 */
export function pcaTex(gates: string[], components: number[][], mean: number[]): string {
  const encode = components.map((row, k) => {
    const terms = row.flatMap((w, i) => (w === 0 ? [] : [{ w, i }]));
    const body = terms
      .map(({ w, i }, j) => signed(w, String.raw`(${gateTex(gates[i])} - ${coefTex(mean[i])})`, j === 0))
      .join(' ');
    return String.raw`z_{${k + 1}} &= ${body || '0'}`;
  });
  const decode = gates.map((gate, i) => {
    const terms = components
      .map((row, k) => signed(row[i], `z_{${k + 1}}`, false))
      .filter((_, k) => components[k][i] !== 0);
    return String.raw`\hat{${gateTex(gate)}} &= ${coefTex(mean[i])} ${terms.join(' ')}`.trim();
  });
  return String.raw`\begin{aligned}${[...encode, ...decode].join(String.raw` \\ `)}\end{aligned}`;
}

/** 時間の範囲の幅の選択肢 [ms]。0 は全体。 */
export const WIDTHS = [200, 1000, 0];

/** 幅 width で始まり start の時間の範囲。幅 0 か、系列が幅より短ければ全体。始まりは系列の中に収める。 */
export function windowOf(start: number, width: number, duration: number): [number, number] {
  if (width <= 0 || width >= duration) return [0, duration];
  const from = Math.min(Math.max(0, start), duration - width);
  return [from, from + width];
}

/** ゲートの線の色。細胞の全ゲートの並び order での位置で決め、学習データのページと同じゲートを同じ色にする。区画の名前を添えた線（H（soma））も同じゲートの色。 */
export function gateColor(label: string, order: string[], palette: readonly string[]): string | undefined {
  const index = order.indexOf(label.replace(/（.*）$/, ''));
  return index < 0 ? undefined : palette[index % palette.length];
}

/** ゲートの空間（座標は群のゲートの順）を、ゲート ix・iy の 2 本の平面へ写す。軌道は線、圧縮の軸は z の付いた点の並び。 */
export function spaceOn(
  space: GateSpace,
  ix: number,
  iy: number,
): {
  data: { label: string; points: { x: number; y: number }[] }[];
  axes: { latent: string; points: { x: number; y: number; z: number }[] }[];
} {
  const data = [];
  for (const trail of space.data) {
    const points = [];
    for (const p of trail.points) points.push({ x: p[ix], y: p[iy] });
    data.push({ label: trail.label, points });
  }
  const axes = [];
  for (const axis of space.axes) {
    const points = [];
    for (let j = 0; j < axis.points.length; j++)
      points.push({ x: axis.points[j][ix], y: axis.points[j][iy], z: axis.z[j] });
    axes.push({ latent: axis.latent, points });
  }
  return { data, axes };
}

/** 横軸 ix・縦軸 iy のゲートの平面の、encoder の等高線の格子。Plot の格子の並び（ys の行ごとに xs の列を続けた 1 列、有限でない値は NaN）にし、
 * 格子が縦横逆に持たれていれば転置する。その組の格子が無ければ（PCA）null。 */
export function levelsOn(
  space: GateSpace,
  ix: number,
  iy: number,
): { xs: number[]; ys: number[]; latents: { latent: string; values: number[] }[] } | null {
  for (const level of space.levels) {
    const straight = level.x === ix && level.y === iy;
    const swapped = level.x === iy && level.y === ix;
    if (!straight && !swapped) continue;
    const xs = straight ? level.xs : level.ys;
    const ys = straight ? level.ys : level.xs;
    const latents = [];
    for (const entry of level.latents) {
      const values: number[] = [];
      for (let row = 0; row < ys.length; row++) {
        for (let col = 0; col < xs.length; col++) {
          const value = straight ? entry.values[row][col] : entry.values[col][row];
          values.push(value ?? NaN);
        }
      }
      latents.push({ latent: entry.latent, values });
    }
    return { xs, ys, latents };
  }
  return null;
}

/** 格子（行の並び）を、Plot の格子の並び（行ごとに続けた 1 列。有限でない値は NaN）にする。 */
export function flatRows(grid: (number | null)[][]): number[] {
  const flat: number[] = [];
  for (const row of grid) for (const value of row) flat.push(value ?? NaN);
  return flat;
}

/** 0 を真ん中にした色の範囲の端。値の絶対値の分位 q（0〜1）で、外れた大きな値に色を取られないようにする。値が無ければ 1。 */
export function symmetricLimit(values: number[], q: number): number {
  const sizes: number[] = [];
  for (const v of values) if (Number.isFinite(v)) sizes.push(Math.abs(v));
  if (sizes.length === 0) return 1;
  sizes.sort((a, b) => a - b);
  const at = sizes[Math.min(sizes.length - 1, Math.floor(q * (sizes.length - 1)))];
  return at > 0 ? at : 1;
}

/** 格子の点 xs を中心に置くための、描く範囲の端 [始まり, 終わり]（点の間隔の半分ずつ外へ）。 */
export function gridEdges(xs: number[]): [number, number] {
  const half = xs.length > 1 ? (xs[1] - xs[0]) / 2 : 0.5;
  return [xs[0] - half, xs[xs.length - 1] + half];
}

/** 軌道の点の範囲を、両側へ幅の 5% 広げてゲートの値の範囲 [0, 1] に収めたもの。点が無ければ [0, 1]。 */
export function gateDomain(values: number[]): [number, number] {
  if (values.length === 0) return [0, 1];
  let low = Infinity;
  let high = -Infinity;
  for (const v of values) {
    low = Math.min(low, v);
    high = Math.max(high, v);
  }
  const pad = Math.max(high - low, 0.01) * 0.05;
  return [Math.max(0, low - pad), Math.min(1, high + pad)];
}

/** 圧縮の軸（z の順に並んだ点）を、図の上の長さで count 等分する点（両端を含む count + 1 個）と、そこでの z。
 * 長さは横 xSpan・縦 ySpan で割って測り、図の縦横の縮尺が違っても見た目で等間隔にする。隣の 2 点の間を線形に補う。 */
export function arcTicks(
  points: { x: number; y: number; z: number }[],
  count: number,
  xSpan: number,
  ySpan: number,
): { x: number; y: number; z: number }[] {
  if (points.length < 2) return [];
  const lengths = [0];
  for (let i = 1; i < points.length; i++) {
    const dx = (points[i].x - points[i - 1].x) / xSpan;
    const dy = (points[i].y - points[i - 1].y) / ySpan;
    lengths.push(lengths[i - 1] + Math.hypot(dx, dy));
  }
  const total = lengths[lengths.length - 1];
  if (total === 0) return [];
  const ticks: { x: number; y: number; z: number }[] = [];
  let i = 1;
  for (let k = 0; k <= count; k++) {
    const target = (total * k) / count;
    while (i < points.length - 1 && lengths[i] < target) i++;
    const a = points[i - 1];
    const b = points[i];
    const piece = lengths[i] - lengths[i - 1];
    const s = piece > 0 ? Math.min(1, Math.max(0, (target - lengths[i - 1]) / piece)) : 0;
    ticks.push({ x: a.x + s * (b.x - a.x), y: a.y + s * (b.y - a.y), z: a.z + s * (b.z - a.z) });
  }
  return ticks;
}
