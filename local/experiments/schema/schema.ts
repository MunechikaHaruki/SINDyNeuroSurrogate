// 実験の宣言（config/experiments.yaml）。frontmatter（description）の文書と、実験の並び experiments の文書の二つ。
// 実験は欄を全部自分で書く。欄の名前は上書きする基準のファイルの名前（models・sim）で、中身はその基準への差分。基準に無いのは群分け groupings、学習データ fits、掃引 sweep、GPU の実測 bench だけ。モデルと系列の名前は中身から付く（learnerName・seriesName）。実験どうしで同じものは YAML のアンカー（&名前・*名前・<<:）で使い回し、ここは上書きの規則を持たない。
// 書ける欄はここの Setting、差分に書ける欄は送る形（base.ts の型）が決める。実験ごとに、何を回して何を見るかの一文 description を書く（測った数値は書かない）。
// 返すのはモデルと系列を値で持つ解決済みの実験（Plan）だけで、resolve.ts と画面は宣言の形を知らない。
import { Document as YamlDocument, isScalar, visit } from 'yaml';
import { z } from 'zod';
import {
  Patch,
  SeriesRef,
  groupings,
  inputOf,
  ModelPatch,
  learnerName,
  learnerOf,
  modelFrom,
  parsed,
  type ModelDecl,
  type Part,
  type Series,
} from './base.ts';

/** 細胞の数。1 刻みのカーネルのブロック（128 細胞）の倍数。 */
const Cells = z.array(z.number().int().positive().multipleOf(128)).nonempty();

/** 測った数値の書き方。説明には書かず、結果はビューアが runs から出す。 */
const MEASURED = /\d\s*(mV|ms|µA|%|回|分|秒)/;

/** 学習データ 1 つ。sim.fit は学習の系列の基準への差分、train_comp は学習する区画。どちらも省けば基準のまま。 */
const Fit = z.strictObject({ 'sim.fit': Patch.optional(), train_comp: z.string().optional() });
type Fit = z.infer<typeof Fit>;

/** 実験の欄。description は何を回して何を見るかの一文、models はモデルの基準（config/models.json）への差分の並びで、その parts は学習器の基準（config/parts.json）への差分。
 * fits は学習データの並びで、各要素は学習の系列の基準（config/sim.fit.json）への差分 sim.fit と学習する区画 train_comp（parts.json の train_comp を上書き）。書かなければ基準の 1 つ。
 * 学習する縮約は fits の要素ごとに 1 つずつの学習器になり、KAM は学習しないので最初の要素の 1 つだけ。
 * groupings は群分けの名前の並びか `{ all: ゲート }`（その全部の群分け）、sim は評価の系列の基準（config/sim.json）への差分（電流 input.spec、置き換える区画 model.replace_targets）に掃引 sweep を添えたもの。
 * bench の series は系列の名前（中身から付いたもの）。
 * bench は GPU の実測で、系列 series ごとに元のモデルとモデル models（名前。省けば全部。GPU のカーネルに載らない AE を外すとき書く）を細胞の数 cells で測る（ncu なら Nsight Compute で 1 刻みのカーネルも）。 */
const Setting = z.strictObject({
  description: z
    .string()
    .min(1)
    .refine(d => !MEASURED.test(d), '説明に測った数値がある（結果はビューアが出す）'),
  models: z.array(ModelPatch).nonempty(),
  fits: z.array(Fit).nonempty().optional(),
  groupings: z.union([
    z.array(z.string()).nonempty(),
    z.strictObject({ all: z.array(z.string().length(1)).nonempty() }),
  ]),
  sim: z.array(SeriesRef).nonempty(),
  bench: z.strictObject({ series: z.array(z.string()).nonempty(), models: z.array(z.string()).nonempty().optional(), cells: Cells, ncu: z.boolean() }).optional(),
});
export type Setting = z.infer<typeof Setting>;

/** GPU の実測 1 つ。model はモデルの名前（null なら元のモデル）、cells は並べる細胞の数、ncu は Nsight Compute で 1 刻みのカーネルを測るか。 */
export type Bench = { name: string; model: string | null; series: string; cells: number[]; ncu: boolean };

/** モデル 1 つ。name は実験の中の名前（`<学習器の名前>.<群分け>`）、method と grouping は図が列を引く名前。 */
export type Model = ModelDecl & { method: string; grouping: string };

/** 解決済みの実験。モデルと系列を値で持ち、pairs が回す組（モデルの名前 × 系列の名前）。
 * groupings と methods は画面が絞り込みに使う名前の並び。名前は実験の中で一意。 */
export type Plan = {
  id: string;
  description: string;
  groupings: string[];
  methods: string[];
  models: Model[];
  series: Record<string, Series>;
  pairs: { model: string; series: string }[];
  /** GPU の実測。無ければ空。 */
  benches: Bench[];
  /** 宣言の欄（description を除く）を、アンカーを開いた YAML のまま。画面の設定はこれをそのまま見せる。 */
  declared: string;
};

/** 宣言のファイルの二つの文書。 */
const Document = z.tuple([
  z.strictObject({ description: z.string().min(1) }),
  z.strictObject({
    experiments: z.record(z.string(), Setting).refine(e => Object.keys(e).length > 0, 'experiments が空'),
  }),
]);

/** 学習器の学習データ（学習の電流と学習する区画）が、そのモデルの上書きを基準の学習データで解いたものと同じか。書き方でなく中身で比べる。 */
function isBase(entry: ModelPatch, part: Part, where: string): boolean {
  const base = learnerOf(entry, [], `${where}：`);
  return JSON.stringify([base.data, base.train_comp]) === JSON.stringify([part.data, part.train_comp]);
}

/** モデルの上書きに、学習データの学習する区画を重ねる。 */
function withFit(entry: ModelPatch, fit: Fit): ModelPatch {
  if (fit.train_comp === undefined) return entry;
  return { ...entry, parts: { ...(entry.parts ?? {}), train_comp: fit.train_comp } };
}

/** 解決済みの実験を組む。回す組は 学習器（仕方 × 学習データ）× 群分け × 系列 の直積。 */
export function build(where: string, id: string, setting: Setting): Plan {
  const { description, models: entries, fits = [{}], groupings: grouping, sim, bench } = setting;
  const groupingList = Array.isArray(grouping) ? grouping : groupings(grouping.all);
  const series: Record<string, Series> = {};
  for (const ref of sim) {
    const { name, series: value } = inputOf(ref, `${where}：`);
    if (series[name])
      throw new Error(`${where}：系列 ${name} が二つある（名前は細胞・電流の種類・置き換える区画から付く）`);
    series[name] = value;
  }
  const models: Model[] = [];
  const methods: string[] = [];
  for (const entry of entries) {
    for (const fit of fits) {
      const part = learnerOf(withFit(entry, fit), fit['sim.fit'] ? [fit['sim.fit']] : [], `${where}：`);
      const kam = part.group.compressor === 'kam';
      if (kam && fit !== fits[0]) continue;
      const method = fits.length > 1 && !kam && !isBase(entry, part, where) ? `${learnerName(part)}-fit-${part.data.target}-${part.train_comp ?? 'all'}` : learnerName(part);
      if (methods.includes(method))
        throw new Error(`${where}：学習器 ${method} が二つある（名前は圧縮器・右辺・潜在の次元・吸収と、fits が二つ以上なら基準と違う学習データから付く）`);
      methods.push(method);
      for (const g of groupingList) models.push({ ...modelFrom(`${method}.${g}`, part, g), method, grouping: g });
    }
  }
  if (new Set(models.map(m => m.name)).size !== models.length) throw new Error(`${where}：モデルの名前が重なる`);
  const pairs = models.flatMap(m => Object.keys(series).map(s => ({ model: m.name, series: s })));
  const benches: Bench[] = [];
  const measured = bench?.models ?? models.map(m => m.name);
  const unknown = measured.filter(name => !models.some(m => m.name === name));
  if (unknown.length > 0)
    throw new Error(`${where}：GPU の実測のモデル ${unknown.join(', ')} が無い（${models.map(m => m.name).join(', ')}）`);
  for (const s of bench?.series ?? []) {
    if (!series[s]) throw new Error(`${where}：GPU の実測の系列 ${s} を回さない（${Object.keys(series).join(', ')}）`);
    for (const model of [null, ...measured])
      benches.push({ name: `${model ?? 'original'}@${s}`, model, series: s, cells: bench!.cells, ncu: bench!.ncu });
  }
  const { description: _, ...fields } = setting;
  const declared = yamlOf(fields);
  return { id, description, groupings: groupingList, methods, models, series, pairs, benches, declared };
}

/** 宣言の欄を YAML に書く。値だけを持つ配列と表は宣言の書き方に合わせて 1 行（[a, b]・{ k: v }）にする。 */
function yamlOf(fields: unknown): string {
  const doc = new YamlDocument(fields, { aliasDuplicateObjects: false });
  visit(doc, {
    Seq: (_, node) => void (node.items.every(isScalar) && (node.flow = true)),
    Map: (_, node) => void (node.items.every(pair => isScalar(pair.value)) && (node.flow = true)),
  });
  return doc.toString({ lineWidth: 0, flowCollectionPadding: false });
}

/** 宣言を解決済みの実験の並びにする（書いた順）。doc は宣言の YAML を読んだ二つの文書。 */
export function plansOf(doc: unknown): Plan[] {
  const where = 'config/experiments.yaml';
  const [, body] = parsed(Document, where, doc);
  return Object.entries(body.experiments).map(([id, setting]) => build(`${where} の ${id}`, id, setting));
}
