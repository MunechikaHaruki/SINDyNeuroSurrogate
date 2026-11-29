// theory のページの宣言 theory.yaml の型（zod）と、ラベル・参照・リンクの拾い方。ページ（page.svelte）と置き方の検査（../viewer.test.ts）が使うので、Svelte も CSS も引かない。
// 宣言は頭の文書（道案内と原典）と、本文（節の題 → 部品の並び。書いた順に描く）からなる。
// 部品は式・定義・定理・図・表だけで、図は名前で同じ名前のディレクトリの figures.svelte に描かせる（実験群は run の答えの図、theory はその場で計算する図）。
import { parseAllDocuments } from 'yaml';
import { z } from 'zod';

/** 文の欄。$…$・**…**・[文字](href)・@ラベル を含められる。 */
const text = z.string();
/** ラベル。本文から @ラベル で引く。 */
const label = z.string().regex(/^[a-z0-9]+(?:-[a-z0-9]+)*$/);

const Eq = z.strictObject({ eq: text, means: text.optional() });
const Def = z.strictObject({
  def: label,
  symbol: text.optional(),
  eq: text.optional(),
  means: text.optional(),
  unit: text.optional(),
});
const Theorem = z.strictObject({
  theorem: label,
  means: text.optional(),
  from: z.array(text).optional(),
  show: text.optional(),
  calc: z.array(z.strictObject({ eq: text, by: text.optional() })).min(2),
});
const Figure = z.strictObject({
  figure: text,
  kicker: text.optional(),
  title: text.optional(),
  caption: text.optional(),
  note: text.optional(),
});
const Table = z.strictObject({ table: z.strictObject({ head: z.array(text), rows: z.array(z.array(text)).min(1) }) });
const Block = z.union([Def, Theorem, Figure, Table, Eq]);
export type Block = z.infer<typeof Block>;

/** 本文。節の題 → 部品の並び。 */
const Body = z.record(z.string(), z.array(Block));
/** 頭の文書。道案内 description、原典 sources、実験群のページなら実験ごとの説明 experiments（実験の id → 何を回して何を見るかの一文）。 */
const Front = z.strictObject({
  description: text,
  sources: z.array(text).optional(),
  experiments: z.record(z.string(), text).optional(),
});

export type Page = {
  /** 頭の文書の道案内。 */
  description: string;
  sources: string[];
  /** 実験の id → 説明。実験群のページだけが持つ。 */
  experiments: Record<string, string>;
  /** 節を書いた順に。 */
  sections: [title: string, blocks: Block[]][];
};

/** 宣言のファイルを読み、型で確かめる。合わなければ理由を投げる。 */
export function parsePage(source: string): Page {
  const docs = parseAllDocuments(source).map(doc => {
    if (doc.errors.length > 0) throw doc.errors[0]!;
    return doc.toJS() as unknown;
  });
  if (docs.length !== 2) throw new Error('頭の文書（--- で囲む）と本文の 2 つの文書で書く');
  const front = Front.parse(docs[0]);
  return {
    description: front.description,
    sources: front.sources ?? [],
    experiments: front.experiments ?? {},
    sections: Object.entries(Body.parse(docs[1])),
  };
}

/** 節の題の飛び先（空白を - に）。 */
export const anchorOf = (title: string) => title.replace(/\s+/g, '-');

/** 宣言の部品をすべて、節の順に。 */
const blocksOf = (p: Page) => p.sections.flatMap(([, blocks]) => blocks);

/** 式の左辺（最初の = より前）。:= の : と揃えの & を外す。 */
function leftSide(eq: string): string | undefined {
  const i = eq.search(/(?<![<>!\\])=/);
  return i < 0
    ? undefined
    : eq
        .slice(0, i)
        .replace(/[:&\s]+$/, '')
        .trim() || undefined;
}

/** ページの中のラベルと表示。定義は記号（無ければ式の左辺）、定理はラベルを出す。 */
export function labelsOf(p: Page): { name: string; text: string }[] {
  return blocksOf(p).flatMap(b => {
    if ('def' in b) {
      const symbol = b.symbol ?? (b.eq === undefined ? undefined : leftSide(b.eq));
      return [{ name: b.def, text: symbol ? `$${symbol}$` : b.def }];
    }
    return 'theorem' in b ? [{ name: b.theorem, text: b.theorem }] : [];
  });
}

/** ページの中の飛び先。ラベルと節の題。 */
export function anchorsOf(p: Page): Set<string> {
  return new Set([...labelsOf(p).map(l => l.name), ...p.sections.map(([title]) => anchorOf(title))]);
}

/** 宣言の文（式とラベルを除く）。参照とリンクを拾うのに使う。 */
export function textsOf(p: Page): string[] {
  return [
    ...p.sections.map(([title]) => title),
    ...blocksOf(p).flatMap(b => {
      if ('table' in b) return [...b.table.head, ...b.table.rows.flat()];
      if ('calc' in b) return [b.means, ...(b.from ?? []), ...b.calc.map(s => s.by)];
      if ('figure' in b) return [b.kicker, b.title, b.caption, b.note];
      return [b.means];
    }),
  ].filter((t): t is string => t !== undefined);
}

/** 文の @ラベル。導出の仮定 @h<数> は外す。 */
export function refsOf(texts: string[]): string[] {
  return texts
    .flatMap(t => [...t.matchAll(/@([a-z0-9][a-z0-9-]*)/g)].map(m => m[1]!))
    .filter(ref => !/^h\d+$/.test(ref));
}

/** 文の [文字](href) の href。$…$ の中は見ない。 */
export function linksOf(texts: string[]): string[] {
  return texts.flatMap(t => [...t.replace(/\$[^$]+\$/g, '').matchAll(/\[[^\]]+\]\(([^)\s]+)\)/g)].map(m => m[1]!));
}
