// ビューアの置き方の検査：ディレクトリは画面と一対一（experiment/・reports/）と、画面に出ない仕組みの lib/ だけ。実験と report の名前は URL の # で重ならず、
// Svelte の report は在る実験を読み、YAML の report は型と飛び先が合い、実験のページのタブは run の置き場の名前で、
// ビューアの外から引くのは口の型と元のモデルの物理定数と、local/package.json の依存だけ。
import { expect, test } from 'bun:test';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import type { Plans } from '../../shared/spec.ts';
import { anchorsOf, labelsOf, linksOf, parsePage, refsOf, textsOf } from './lib/yaml-page.ts';
import type { Report } from './lib/report.ts';

/** run の置き場（runs/ の直下）の名前。実験のページ experiment/ は page とこの名前のタブだけを置く。 */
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
const REPORTS = join(import.meta.dir, 'reports');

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

/** reports/ の直下の、拡張子 ext の report の名前。 */
const reportsOf = (ext: string) =>
  readdirSync(REPORTS)
    .filter(f => f.endsWith(ext))
    .map(f => f.slice(0, -ext.length));

/** Svelte の report の module の report。 */
function svelteReport(name: string): Report {
  const source = readFileSync(join(REPORTS, `${name}.svelte`), 'utf8');
  const start = source.indexOf('{', source.indexOf('export const report'));
  // 値は文字列と文字列の配列だけの object literal なので、そのまま評価して読む
  return new Function(`return ${source.slice(start, source.indexOf('};', start) + 1)}`)() as Report;
}

test('the directories follow the screen (experiment/, reports/) with the invisible machinery in lib/', () => {
  const dirs = readdirSync(import.meta.dir, { withFileTypes: true }).filter(e => e.isDirectory());
  expect(dirs.map(e => e.name).sort()).toEqual(['experiment', 'lib', 'reports']);
});

test('reports/ holds Svelte reports, YAML reports and the figure directories of YAML reports only', () => {
  const yaml = reportsOf('.yaml');
  for (const entry of readdirSync(REPORTS, { withFileTypes: true }).filter(e => e.name !== '.DS_Store')) {
    if (entry.isDirectory()) expect(yaml, `reports/${entry.name}/ は YAML の report の図と計算でない`).toContain(entry.name);
    else expect(entry.name, `reports/${entry.name} は report でない`).toMatch(/\.(svelte|yaml)$/);
  }
});

test('experiments, Svelte reports and YAML reports have different names, so the # of the URL opens one thing', () => {
  const all = [...PLANS.experiments.map(e => e.id), ...reportsOf('.svelte'), ...reportsOf('.yaml'), 'all'];
  expect(all.filter((n, i) => all.indexOf(n) !== i)).toEqual([]);
});

test('each Svelte report says what it shows and reads only declared experiments', () => {
  const declared = PLANS.experiments.map(e => e.id);
  for (const name of reportsOf('.svelte')) {
    const report = svelteReport(name);
    expect(report.description.length, `reports/${name}.svelte の description が空`).toBeGreaterThan(0);
    expect(report.experiments.length, `reports/${name}.svelte が読む実験が無い`).toBeGreaterThan(0);
    for (const id of report.experiments)
      expect(declared, `reports/${name}.svelte の実験 ${id} は宣言に無い`).toContain(id);
  }
});

test('each YAML report fits the type, its references and links point at what exists, and its figures have a figures.svelte', () => {
  const problems: string[] = [];
  for (const name of reportsOf('.yaml')) {
    const file = `reports/${name}.yaml`;
    const declared = parsePage(readFileSync(join(import.meta.dir, file), 'utf8'));
    const labels = labelsOf(declared).map(l => l.name);
    for (const label of labels.filter((n, i) => labels.indexOf(n) !== i))
      problems.push(`${file} のラベル ${label} が重なる`);
    const anchors = anchorsOf(declared);
    const texts = textsOf(declared);
    for (const ref of refsOf(texts)) if (!labels.includes(ref)) problems.push(`${file} の @${ref} のラベルが無い`);
    for (const href of linksOf(texts))
      if (href.startsWith('#') ? !anchors.has(href.slice(1)) : !/^[a-z][a-z0-9+.-]*:/i.test(href))
        problems.push(`${file} の ${href} の飛び先が無い（ページの中は #<ラベル>・#<節の題>、外は https://…）`);
    const figures = declared.sections.some(([, blocks]) => blocks.some(b => 'figure' in b));
    if (figures && !existsSync(join(REPORTS, name, 'figures.svelte')))
      problems.push(`${file} は図を持つのに reports/${name}/figures.svelte が無い`);
  }
  expect(problems).toEqual([]);
});

test('experiment/ holds the page and tabs named after the places of runs (parts, models, inputs, bench)', () => {
  for (const name of names('experiment'))
    expect([...KINDS, 'page'], `experiment/${name} は run の置き場の名前でない`).toContain(name);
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
