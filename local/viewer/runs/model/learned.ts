// 学習した縮約の学習器の部品（learned.svelte）の書き方。PCA の encoder と decoder の数値入りの式と、SINDy の学習した右辺を LaTeX に組む。
// 学習データの上の時間の範囲の選び方（WIDTHS・windowOf）はモデルのページも使う。
import type { GateSpace, SindyEquation } from '../../../../shared/api/model.ts';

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

/** 係数のヒートマップの 1 マス。term は基底関数（レートの因子 × 単項）、target は当てる対象の時間微分（\\dot{z}_{1}）で、どちらも LaTeX。xi は係数（疎回帰で落とした項は 0）。 */
export type CoefficientCell = { term: string; target: string; xi: number };

/** 学習した式を、基底関数 × 対象の係数のマスにする。基底関数は項ライブラリの順（レートの因子ごと、因子の無い項は最後）。 */
export function coefficientCells(equations: SindyEquation[]): CoefficientCell[] {
  const cells: CoefficientCell[] = [];
  for (const equation of equations) {
    const target = dotTex(equation.target);
    for (const group of equation.groups) {
      for (const term of group.terms) {
        const parts = [group.rate, term.monomial].filter(p => p !== '' && p !== '1');
        const name = parts.length === 0 ? '1' : [group.rate === '' ? '' : featureTex(group.rate), term.monomial === '1' ? '' : term.monomial].filter(Boolean).join(String.raw`\,`);
        cells.push({ term: name, target, xi: term.xi });
      }
    }
  }
  return cells;
}

/** 係数の表。横が基底関数 terms、縦が当てる対象の時間微分 targets（どちらも LaTeX）、values[対象][基底関数] が係数、limit は色の幅（係数の絶対値の最大）。 */
export function coefficientGrid(equations: SindyEquation[]): { terms: string[]; targets: string[]; values: number[][]; limit: number } {
  const cells = coefficientCells(equations);
  const terms = [...new Set(cells.map(c => c.term))];
  const targets = [...new Set(cells.map(c => c.target))];
  const values = targets.map(() => terms.map(() => 0));
  let limit = 0;
  for (const c of cells) {
    values[targets.indexOf(c.target)][terms.indexOf(c.term)] = c.xi;
    limit = Math.max(limit, Math.abs(c.xi));
  }
  return { terms, targets, values, limit };
}
