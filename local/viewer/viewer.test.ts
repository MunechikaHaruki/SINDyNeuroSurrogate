// ビューアの置き方の検査：群のページは宣言の群と一つずつ、theory の宣言は型と飛び先が合い、タブは run の置き場の名前で、
// ビューアの外から引くのは口の型と元のモデルの物理定数と、local/package.json の依存だけ。
import { expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import type { Plans } from '../../shared/spec.ts';
import { anchorsOf, labelsOf, linksOf, parsePage, refsOf, textsOf } from './theory/page.ts';

/** run の置き場（runs/ の直下）の名前。タブの部品 tabs/ はこの名前だけに置く。 */
const KINDS = ['parts', 'models', 'inputs', 'bench'];
/** 研究コードの repo。 */
const CODE = resolve(import.meta.dir, '../..');
/** 宣言の写し。ビューアは宣言を読まないので、置き方の検査もこれを読む。 */
const PLANS = JSON.parse(readFileSync(join(CODE, 'local/experiments/resolved/plans.json'), 'utf8')) as Plans;
/** 手元の npm の依存。ビューアが名前で引いてよいパッケージ。 */
const DEPENDENCIES = Object.keys(
  (JSON.parse(readFileSync(join(CODE, 'local/package.json'), 'utf8')) as { dependencies: Record<string, string> })
    .dependencies,
);

/** ディレクトリの下のファイルの、拡張子（.svelte・.ts・.test.ts）を除いた名前。 */
function names(dir: string): string[] {
  return [
    ...new Set(readdirSync(join(import.meta.dir, dir)).map(f => f.replace(/(\.test)?\.(svelte|ts)$/, ''))),
  ].sort();
}

/** ビューアの、テストでない .ts と .svelte。 */
function sources(): string[] {
  return readdirSync(import.meta.dir, { recursive: true, withFileTypes: true })
    .filter(e => e.isFile() && /\.(svelte|ts)$/.test(e.name) && !e.name.endsWith('.test.ts'))
    .map(e => join(e.parentPath, e.name));
}

/** 群のページ pages/<群>.svelte の、module の experiments（実験の id → 説明）。 */
function pageExperiments(group: string): Record<string, string> {
  const source = readFileSync(join(import.meta.dir, 'pages', `${group}.svelte`), 'utf8');
  const start = source.indexOf('{', source.indexOf('export const experiments'));
  // 値は文字列だけの対象（object literal）なので、そのまま評価して読む
  return new Function(`return ${source.slice(start, source.indexOf('};', start) + 1)}`)() as Record<string, string>;
}

test('pages/ holds one page <group>.svelte for each group of the declarations', () => {
  const pages = readdirSync(join(import.meta.dir, 'pages')).filter(n => n !== '.DS_Store');
  expect(pages.sort()).toEqual(PLANS.groups.map(g => `${g.name}.svelte`).sort());
});

test('the declaration theory/theory.yaml fits the type, and its references and links point at what exists', () => {
  const file = 'theory/theory.yaml';
  const declared = parsePage(readFileSync(join(import.meta.dir, file), 'utf8'));
  const problems: string[] = [];
  const labels = labelsOf(declared).map(l => l.name);
  for (const name of labels.filter((n, i) => labels.indexOf(n) !== i))
    problems.push(`${file} のラベル ${name} が重なる`);
  const anchors = anchorsOf(declared);
  const texts = textsOf(declared);
  for (const ref of refsOf(texts)) if (!labels.includes(ref)) problems.push(`${file} の @${ref} のラベルが無い`);
  for (const href of linksOf(texts))
    if (href.startsWith('#') ? !anchors.has(href.slice(1)) : !/^[a-z][a-z0-9+.-]*:/i.test(href))
      problems.push(`${file} の ${href} の飛び先が無い（ページの中は #<ラベル>・#<節の題>、外は https://…）`);
  expect(problems).toEqual([]);
});

/** 測った数値の書き方。説明には書かず、結果は図と表が runs から出す。 */
const MEASURED = /\d\s*(mV|ms|µA|%|回|分|秒)/;

test('each group page describes exactly the experiments its group declares, without measured numbers', () => {
  const problems: string[] = [];
  for (const group of PLANS.groups) {
    const page = `pages/${group.name}.svelte`;
    const experiments = pageExperiments(group.name);
    const declared = PLANS.experiments.filter(e => e.group === group.name).map(e => e.id);
    for (const id of declared) if (!experiments[id]) problems.push(`${page} に実験 ${id} の説明が無い`);
    for (const [id, text] of Object.entries(experiments)) {
      if (!declared.includes(id)) problems.push(`${page} の実験 ${id} は群に無い`);
      if (MEASURED.test(text)) problems.push(`${page} の実験 ${id} の説明に測った数値がある（結果は図と表が出す）`);
    }
  }
  expect(problems).toEqual([]);
});

test('tabs/ holds only files named after the places of runs (parts, models, inputs, bench)', () => {
  for (const name of names('tabs')) expect(KINDS, `tabs/${name} は run の置き場の名前でない`).toContain(name);
});

/** ビューアの外で引いてよいもの：口の型と、元のモデルの物理定数（その場で計算する図が使う）。 */
const OPEN = (path: string) => path === 'shared/api.ts' || /^remote\/neurosurrogate\/physics\/[^/]+\.json$/.test(path);

test('the viewer takes from outside itself only the API types, the physical constants and the packages of local/package.json', () => {
  const crossing: string[] = [];
  for (const file of sources()) {
    const at = relative(import.meta.dir, file);
    for (const [, path] of readFileSync(file, 'utf8').matchAll(/(?:from |import\()'([^']+)'/g)) {
      if (path.startsWith('.')) {
        const target = resolve(dirname(file), path);
        if (!target.startsWith(import.meta.dir) && !OPEN(relative(CODE, target)))
          crossing.push(`${at} → ${relative(CODE, target)}`);
        continue;
      }
      const name = path.startsWith('@') ? path.split('/').slice(0, 2).join('/') : path.split('/')[0]!;
      if (!/^(node|bun):/.test(name) && !DEPENDENCIES.includes(name)) crossing.push(`${at} → ${path}`);
    }
  }
  expect(crossing).toEqual([]);
});
