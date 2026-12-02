// 実験の宣言（config/experiments.yaml）。frontmatter（description）の文書と、実験の並び experiments の文書の二つ。
// 実験は欄を全部自分で書く。欄の名前は上書きする基準のファイルの名前（models・sim・sim.fit）で、中身はその基準への差分。基準に無いのは群分け groupings と掃引 sweep と GPU の実測 bench だけ。モデルと系列の名前は中身から付く（learnerName・seriesName）。実験どうしで同じものは YAML のアンカー（&名前・*名前・<<:）で使い回し、ここは上書きの規則を持たない。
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
  type Series,
} from './base.ts';

/** 細胞の数。1 刻みのカーネルのブロック（128 細胞）の倍数。 */
const Cells = z.array(z.number().int().positive().multipleOf(128)).nonempty();

/** 測った数値の書き方。説明には書かず、結果はビューアが runs から出す。 */
const MEASURED = /\d\s*(mV|ms|µA|%|回|分|秒)/;

/** 実験の欄。description は何を回して何を見るかの一文、models はモデルの基準（config/models.json）への差分の並びで、その parts は学習器の基準（config/parts.json）への差分。
 * sim.fit は学習の系列の基準（config/sim.fit.json）への差分で、実験のどのモデルも同じ学習の入力を使う。
 * groupings は群分けの名前の並びか `{ all: ゲート }`（その全部の群分け）、sim は評価の系列の基準（config/sim.json）への差分（電流 input.spec、置き換える区画 model.replace_targets）に掃引 sweep を添えたもの。
 * bench の series は系列の名前（中身から付いたもの）。
 * bench は GPU の実測で、系列 series ごとに元のモデルと全部のモデルを細胞の数 cells で測る（ncu なら Nsight Compute で 1 刻みのカーネルも）。 */
const Setting = z.strictObject({
  description: z
    .string()
    .min(1)
    .refine(d => !MEASURED.test(d), '説明に測った数値がある（結果はビューアが出す）'),
  models: z.array(ModelPatch).nonempty(),
  'sim.fit': Patch.optional(),
  groupings: z.union([
    z.array(z.string()).nonempty(),
    z.strictObject({ all: z.array(z.string().length(1)).nonempty() }),
  ]),
  sim: z.array(SeriesRef).nonempty(),
  bench: z.strictObject({ series: z.array(z.string()).nonempty(), cells: Cells, ncu: z.boolean() }).optional(),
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

/** 解決済みの実験を組む。回す組は 学習器 × 群分け × 系列 の直積。 */
export function build(where: string, id: string, setting: Setting): Plan {
  const { description, models: entries, 'sim.fit': fit, groupings: grouping, sim, bench } = setting;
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
    const part = learnerOf(entry, fit ? [fit] : [], `${where}：`);
    const method = learnerName(part);
    if (methods.includes(method))
      throw new Error(`${where}：学習器 ${method} が二つある（名前は圧縮器・右辺・潜在の次元・吸収から付く）`);
    methods.push(method);
    for (const g of groupingList) models.push({ ...modelFrom(`${method}.${g}`, part, g), method, grouping: g });
  }
  if (new Set(models.map(m => m.name)).size !== models.length) throw new Error(`${where}：モデルの名前が重なる`);
  const pairs = models.flatMap(m => Object.keys(series).map(s => ({ model: m.name, series: s })));
  const benches: Bench[] = [];
  for (const s of bench?.series ?? []) {
    if (!series[s]) throw new Error(`${where}：GPU の実測の系列 ${s} を回さない（${Object.keys(series).join(', ')}）`);
    for (const model of [null, ...models.map(m => m.name)])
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
