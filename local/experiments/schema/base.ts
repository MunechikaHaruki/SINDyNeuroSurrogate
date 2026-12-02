// 基準のファイル。resolved/ の spec と同じ形の JSON を、resolved/ の置き場と同じ名前で置き、実験はそこからの差分で書く（実験群は schema.ts）。resolve が埋める欄（format・device・ハッシュで指す欄・群のゲート、学習器の cell・form）は null で置く。
// config/models.json はモデル 1 つ（models/。細胞と形の正本）、config/parts.json は学習器 1 つ（parts/。群のゲートは群分けが、学習の入力は学習の電流が決める）、
// config/sim.json は評価の系列 1 本（sim/<系列>/<モデル>/。電流 input.spec と置き換える区画 model.replace_targets）、config/sim.fit.json は学習の系列 1 本（sim/fit.<系列>/）、config/measures.json は比べる物差し。基準はそれぞれ 1 つだけで、どの指し方もそこからの差分。
// 差分は JSON Merge Patch（RFC 7386：オブジェクトは欄ごとに重ね、null はその欄を消し、ほかは置き換える。そのため null という値は差分で書けない）で順に当て、当てた結果を送る形の型で確かめる（書ける欄は送る形が決める）。
// 学習器は名前（learnerDiff の文法）が宣言そのもので、系列は差分から名前を付ける（seriesName）。掃引（どの電流パラメータをどの値で振るか）は送る形に無く、系列の指し方 `{ sweep, ...差分 }` だけが持つ。
// テスト専用のモデルは隣の test-models.ts が持つ。形は ../../../shared/spec.ts。綴りの確かめはここと、pytest が Python のドメインに当てて見る（remote/tests/test_surrogate.py）。
import { readFileSync } from 'node:fs';
import { z } from 'zod';
import { TEST_COMMON, TEST_DECLARATIONS } from './test-models.ts';
import type { Group, PlanSeries, SurrogateConfig } from '../../../shared/spec.ts';

/** 評価の系列 1 本。電流（掃引する前）と掃引と、置き換えたモデルの側の置換範囲（置換するノード名。互換かどうかは Python が名前ごとに検証する）。
 * 送る spec では、掃引の点ごとの入力（run の置き場の inputs/<鍵>/）と、範囲（列の名前の @ の後ろ）に分かれる。 */
export type Series = PlanSeries;

/** モデル 1 つの宣言。name はモデルの名前（実験の中の `<学習器の名前>.<群分け>` かテストの名前）で、同一性には入らない。config は群ごとの学習器の設定と、それらを組む形。 */
export type ModelDecl = { name: string; config: SurrogateConfig };

/** 宣言を形に当てる。誤りはどこの何かが分かる一文にする。 */
export function parsed<T>(schema: z.ZodType<T>, where: string, value: unknown): T {
  const result = schema.safeParse(value);
  if (!result.success) throw new Error(`${where}：${z.prettifyError(result.error)}`);
  return result.data;
}

type Json = unknown;
const isObject = (v: Json): v is Record<string, Json> => typeof v === 'object' && v !== null && !Array.isArray(v);

/** JSON Merge Patch。オブジェクトは欄ごとに重ね、null はその欄を消し、配列や値は置き換える。 */
export function patched(target: Json, patch: Json): Json {
  if (!isObject(patch)) return structuredClone(patch);
  const out: Record<string, Json> = isObject(target) ? structuredClone(target) : {};
  for (const [key, value] of Object.entries(patch)) {
    if (value === null) delete out[key];
    else out[key] = patched(out[key], value);
  }
  return out;
}

/** 掃引の書き方 `{ <電流パラメータ>: [値...] }`。振るパラメータは 1 つで、値は重ならない。 */
const SweepShape = z
  .record(z.string(), z.array(z.number()).nonempty())
  .refine(s => Object.keys(s).length === 1, '掃引は電流パラメータ 1 つ（{ value: [0, 2.5] } の形）')
  .refine(s => Object.values(s).every(v => new Set(v).size === v.length), '掃引の値が重なる');

/** 基準に重ねる差分。 */
export const Patch = z.record(z.string(), z.unknown());
export type Patch = z.infer<typeof Patch>;
/** 系列の指し方。系列の基準からの差分に、掃引 sweep を添えたもの（名前は中身から付く。seriesName）。 */
export const SeriesRef = z.looseObject({ sweep: SweepShape.optional() });
export type SeriesRef = z.infer<typeof SeriesRef>;

const CONFIG = new URL('../config/', import.meta.url);

/** config/<名前> の JSON。 */
function config(name: string): Json {
  return JSON.parse(readFileSync(new URL(name, CONFIG), 'utf8'));
}

/** 誤りの文に出す差分。当てた順に並べる。 */
function shown(diff: Patch, commons: Patch[]): string {
  const all = [diff, ...commons].filter(p => Object.keys(p).length > 0);
  return all.length === 0 ? '' : ` に差分 ${all.map(p => JSON.stringify(p)).join(' → ')}`;
}

/** 置き換えたモデルを元のモデルと比べる物差し。coincidence_window は Γ の許容幅 Δ [ms]（2026-10-27 に決めた値）で、API の series に頼み方で渡す。 */
export const MEASURES = parsed(
  z.strictObject({ coincidence_window: z.number().positive() }),
  'config/measures.json',
  config('measures.json'),
);

// ---- 学習器とモデル

const SimSpec = z.strictObject({
  target: z.string(),
  current_type: z.string(),
  dt: z.number().positive(),
  current_params: z.record(z.string(), z.number()),
  stim: z.string().optional(),
});
type Sim = z.infer<typeof SimSpec>;

/** resolve が埋める欄。基準では null。 */
const FILLED = z.null();

/** モデル 1 つの基準の形（config/models.json。resolved/ の models/ の spec の形）。absorbed は膜電位へ吸収するゲート（大文字の状態の名前、`["M"]`）で、学習器の名前が足す。 */
const ModelsFile = z
  .strictObject({
    format: FILLED,
    device: FILLED,
    kind: z.literal('model'),
    cell: z.string(),
    form: z.enum(['hybrid', 'sindy']),
    absorbed: z.array(z.string()).nonempty().optional(),
    parts: FILLED,
  })
  .refine(m => m.absorbed === undefined || m.form === 'hybrid', 'absorbed は hybrid だけ');
/** 学習器 1 つの基準の形（config/parts.json。resolved/ の parts/ の spec の形）。cell・form はモデルから、群のゲートは群分けから、学習の入力は学習の系列から埋まる。 */
const PartsFile = z.strictObject({
  format: FILLED,
  device: FILLED,
  kind: z.literal('part'),
  cell: FILLED,
  form: FILLED,
  group: z.strictObject({
    gates: FILLED,
    compressor: z.enum(['pca', 'ae', 'kam']),
    d: z.number().int().positive(),
    rhs: z.enum(['sindy', 'ude', 'kam']),
    compressor_params: z.record(z.string(), z.unknown()),
    rhs_params: z.looseObject({
      library_specs: z.array(z.strictObject({ type: z.string(), gates: z.string().optional() })).optional(),
    }),
  }),
  input: FILLED,
  train_comp: z.string().nullable(),
});
/** 系列 1 本の基準の形（config/sim.json・config/sim.fit.json。resolved/ の sim/ の spec の形）。spec は電流の形。 */
function simFile<S extends z.ZodType>(spec: S) {
  return z.strictObject({
    format: FILLED,
    device: FILLED,
    kind: z.literal('sim'),
    input: z.strictObject({ spec }),
    model: z.strictObject({ surrogate: FILLED, replace_targets: z.array(z.string()).nonempty() }),
  });
}
const FitFile = simFile(SimSpec);

/** 学習器 1 つ。モデルの細胞と形、学習器の群（ゲートを除く）と学習区画、学習の入力の電流 data、吸収するゲート absorbed。 */
export type Part = {
  cell: string;
  form: 'hybrid' | 'sindy';
  group: Omit<z.infer<typeof PartsFile>['group'], 'gates'>;
  train_comp: string | null;
  data: Sim;
  absorbed?: string[];
};

const MODELS = config('models.json');
const PARTS = config('parts.json');
const FIT = config('sim.fit.json');
/** 学習の系列で置き換える区画（sim.fit.json の model.replace_targets）。 */
const TRAIN_REPLACE = parsed(FitFile, 'config/sim.fit.json', FIT).model.replace_targets;

/** 学習器を値にする。parts.json に差分 parts を、sim.fit.json に学習の電流への差分 train を、models.json に差分 models を当てて形を確かめる。where は誤りの文に出す場所、label は学習器の名前。 */
export function partOf(parts: Patch, train: Patch[] = [], where = '', label = '基準', models: Patch = {}): Part {
  const at = `${where}学習器 ${label}`;
  const model = parsed(ModelsFile, `${at} のモデル${shown(models, [])}`, patched(MODELS, models));
  const part = parsed(PartsFile, `${at}${shown(parts, [])}`, patched(PARTS, parts));
  const fit = parsed(FitFile, `${at} の学習の系列${shown({}, train)}`, train.reduce(patched, FIT));
  if (fit.model.replace_targets.join('+') !== TRAIN_REPLACE.join('+'))
    throw new Error(`${at}：学習の系列の置き換える区画は config/sim.fit.json で決める`);
  const { gates: _, ...group } = part.group;
  const { cell, form, absorbed } = model;
  return { cell, form, group, train_comp: part.train_comp, data: fit.input.spec, ...(absorbed ? { absorbed } : {}) };
}

const COMPRESSORS = ['pca', 'ae', 'kam'] as const;
const RHS = ['sindy', 'ude', 'kam'] as const;

/** 学習器の名前（`<圧縮器>-<右辺>[-d<潜在>][-absorb-<ゲート>]`、圧縮器と右辺が同じなら 1 語。例 kam、kam-absorb-m、pca-sindy、ae-sindy-d5）を、parts.json への差分 parts と models.json への差分 models（吸収するゲート）にする。
 * 名前が宣言そのもので、名前に出ない設定は書けない。文法に合わないか、書き方が一通りでなければ投げる。 */
export function learnerDiff(name: string): { parts: Patch; models: Patch } {
  const match = /^([a-z]+)(?:-([a-z]+))?(?:-d(\d+))?(?:-absorb-([a-z](?:\+[a-z])*))?$/.exec(name);
  const [, compressor, rhs = compressor, d, absorbed] = match ?? [];
  if (!COMPRESSORS.includes(compressor as never) || !RHS.includes(rhs as never))
    throw new Error(
      `学習器 ${name} は <圧縮器>-<右辺>[-d<潜在>][-absorb-<ゲート>] でない（圧縮器 ${COMPRESSORS.join('・')}、右辺 ${RHS.join('・')}）`,
    );
  if ((compressor === 'kam') !== (rhs === 'kam'))
    throw new Error(`学習器 ${name}：KAM は圧縮器と右辺の両方が kam（kam と書く）`);
  if (rhs === 'ude' && compressor !== 'ae')
    throw new Error(`学習器 ${name}：UDE は AE を一緒に学習するので圧縮器は ae`);
  const group: Patch = { compressor, rhs };
  if (rhs !== 'sindy') group.rhs_params = { library_specs: null };
  if (d !== undefined) group.d = Number(d);
  const canonical = `${compressor === rhs ? compressor : `${compressor}-${rhs}`}${d !== undefined && d !== '1' ? `-d${d}` : ''}${absorbed ? `-absorb-${absorbed}` : ''}`;
  if (canonical !== name) throw new Error(`学習器 ${name} は ${canonical} と書く`);
  return { parts: { group }, models: absorbed ? { absorbed: absorbed.split('+').map(g => g.toUpperCase()) } : {} };
}

/** 名前の学習器を値にする。train は学習の系列（sim.fit.json）への差分（実験の train）。 */
export function learnerOf(name: string, train: Patch[] = [], where = ''): Part {
  const { parts, models } = learnerDiff(name);
  return partOf(parts, train, where, name, models);
}

/** ゲートの群分けを全部並べる。2 つ以上のゲートを入れた群だけを、群の中は `+`、群の間は `_` でつないで名前にし（例 h+n_a+c）、全部が 1 つずつの分け方は除く。減らす状態の少ない順、同じなら名前の順。 */
export function groupings(gates: string[]): string[] {
  let partitions: string[][][] = [[]];
  for (const gate of gates) {
    const next: string[][][] = [];
    for (const blocks of partitions) {
      for (let i = 0; i < blocks.length; i++) next.push(blocks.map((b, j) => (j === i ? [...b, gate] : b)));
      next.push([...blocks, [gate]]);
    }
    partitions = next;
  }
  const list: { name: string; reduced: number }[] = [];
  for (const blocks of partitions) {
    const groups = blocks.filter(b => b.length > 1);
    if (groups.length === 0) continue;
    let reduced = 0;
    for (const g of groups) reduced += g.length - 1;
    list.push({ name: groups.map(g => g.join('+')).join('_'), reduced });
  }
  list.sort((x, y) => x.reduced - y.reduced || x.name.localeCompare(y.name));
  return list.map(g => g.name);
}

/** 群分けの名前（`h+n_a+c`）を状態の名前の群（[['H','N'],['A','C']]）にする。 */
export function groupsOf(grouping: string): string[][] {
  const groups: string[][] = [];
  for (const block of grouping.split('_').map(b => b.split('+'))) {
    if (block.length < 2 || block.some(g => g.length !== 1))
      throw new Error(`群分け ${grouping} の群 ${block.join('+')} は 1 文字のゲートを 2 つ以上 + でつないでいない`);
    groups.push(block.map(g => g.toUpperCase()));
  }
  return groups;
}

/** 学習器を群分けの群の数だけ並べてモデルにする。どの群も同じ学習器の設定で、ゲートだけが違う。name は表示の名前で、同一性には入らない。 */
export function modelFrom(name: string, part: Part, grouping: string): ModelDecl {
  const shared = groupsOf(grouping)
    .flat()
    .filter(g => part.absorbed?.includes(g));
  if (shared.length > 0) throw new Error(`${name} は ${shared.join('・')} を群と吸収の両方に入れている`);
  const groups: Group[] = groupsOf(grouping).map(gates => ({ gates, ...part.group }));
  const { cell, form, data, train_comp, absorbed } = part;
  return { name, config: { cell, form, data, groups, train_comp, ...(absorbed ? { absorbed } : {}) } };
}

// ---- 評価の系列

/** 評価の系列 1 本の基準の形（config/sim.json）。刺激する区画を必ず持つ。 */
const SimFile = simFile(SimSpec.required({ stim: true }));

/** 系列の基準。 */
const SIM = config('sim.json');
/** 評価の系列の名前を付けるときの基準の電流。 */
const INPUT_SPEC = (SIM as { input: { spec: Sim } }).input.spec;

/** 電流の名前：種類（& の後ろ）に、基準 base から変えた値を `.<パラメータ>=<値>` で足す（消した値は none）。種類が基準と違えば値を全部書く。刻みを変えたら dt も。 */
function currentName(spec: Sim, base: Sim): string {
  const kind = spec.current_type.split('&').at(-1);
  const from = spec.current_type === base.current_type ? base.current_params : {};
  const keys = [...new Set([...Object.keys(from), ...Object.keys(spec.current_params)])].sort();
  const changed = keys
    .filter(k => from[k] !== spec.current_params[k])
    .map(k => `${k}=${spec.current_params[k] ?? 'none'}`);
  if (spec.dt !== base.dt) changed.push(`dt=${spec.dt}`);
  return [kind, ...changed].join('.');
}

/** 系列の名前。中身から付ける：`<ネット>-<電流>-in.<注入する区画>-sub.<置き換える区画を + でつないだもの>`。
 * ネットは区画の数を名前に持つ（traub1・traub19）。電流は currentName で、基準 base（評価は config/sim.json、学習は config/sim.fit.json の input.spec）から変えた値を持つ。
 * 例 traub1-steady-in.soma-sub.soma、traub19-train.duration=1000-in.soma-sub.c05+c07+soma+c09+c11。 */
export function seriesName(series: Pick<Series, 'spec' | 'replace_targets'>, base: Sim = INPUT_SPEC): string {
  const { spec } = series;
  return `${spec.target}-${currentName(spec, base)}-in.${spec.stim ?? 'soma'}-sub.${series.replace_targets.join('+')}`;
}

/** 系列を値にする。基準に差分を当てて形を確かめ、指し方の掃引を添えて、中身から名前を付ける。where は誤りの文に出す場所。 */
export function inputOf(ref: SeriesRef, where = ''): { name: string; series: Series } {
  const { sweep: written, ...diff } = parsed(SeriesRef, `${where}系列`, ref);
  const value = patched(SIM, diff);
  const { input, model } = parsed(SimFile, `${where}系列${shown(diff, [])}`, value);
  const { spec } = input;
  const { replace_targets } = model;
  const sweep = written ? (([param, values]) => ({ param, values }))(Object.entries(written)[0]) : null;
  const name = seriesName({ spec, replace_targets });
  if (sweep && sweep.param in spec.current_params)
    throw new Error(`${where}系列 ${name}：掃引する ${sweep.param} を current_params にも書いている（どちらか一方に）`);
  return { name, series: { spec, sweep, replace_targets } };
}

/** モデルの学習の系列。学習用の電流（config.data）を単発で回す入力で、その元のモデルの run が学習器の学習データになる。置き換える区画は sim.fit.json の model.replace_targets。
 * 名前は頭に fit. を付け、学習器の基準の電流から変えた値を持つ（fit.traub1-train-in.soma-sub.soma）。 */
export function trainSeries(config: SurrogateConfig): { name: string; series: Series } {
  const series: Series = { spec: config.data, sweep: null, replace_targets: TRAIN_REPLACE };
  return { name: `fit.${seriesName(series, (FIT as { input: { spec: Sim } }).input.spec)}`, series };
}

/** 基準のファイルを読み込むときに確かめる。 */
partOf({});
inputOf({});

/** テスト専用のモデル。学習器の基準に差分を重ね、テストの共通の差分（学習の電流を縮める）を最後に当てる。 */
export const TESTS: Record<string, ModelDecl> = {};
for (const [name, { grouping, train, models, ...parts }] of Object.entries(TEST_DECLARATIONS))
  TESTS[name] = modelFrom(
    name,
    partOf(parts, [...(train ? [train] : []), TEST_COMMON], `テスト ${name} の `, name, models),
    grouping,
  );
