// ビューアの置き方の検査：入口 viewer.svelte が、実験の画面（experiments/ の experiments.svelte と runs/）と書き物 reports/ を並べ、両方が使う部品は lib/（app/・draw/）に置く。実験の画面と書き物は互いを使わず、実験の画面は隣の宣言（config/・schema/・resolved/）も読まない（API の答えだけを使う）。
// 実験と書き物の名前は URL の # で重ならず、svx の report と Svelte のページは道案内を持ち、実験のページの部品は画面の口の名前で、
// ビューアの外から引くのは口の型と元のモデルの物理定数と、local/package.json の依存だけ。
import { expect, test } from 'bun:test';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import type { Plans } from '../shared/spec.ts';
import { parseAllDocuments } from 'yaml';

/** 画面の口の名前（shared/api.ts の Api）。実験のページの部品 runs/ はこの名前だけを置く（口だけが使う部品は同じ名前のディレクトリ）。 */
const SCREENS = ['compare', 'inputs', 'model', 'bench'];
/** 研究コードの repo。 */
const CODE = resolve(import.meta.dir, '..');
/** 宣言の写し。ビューアは宣言を読まないので、置き方の検査もこれを読む。 */
const PLANS = JSON.parse(readFileSync(join(CODE, 'local/experiments/resolved/plans.json'), 'utf8')) as Plans;
/** 手元の npm の依存。ビューアが名前で引いてよいパッケージ。 */
const DEPENDENCIES = Object.keys(
  (JSON.parse(readFileSync(join(CODE, 'local/package.json'), 'utf8')) as { dependencies: Record<string, string> })
    .dependencies,
);
/** 書き物の置き場。 */
const REPORTS = join(import.meta.dir, 'reports');
/** 書き物の置き場のうち report でないもの：書き物が共有する模式図と、固まる前の試作の作業場（Git の外）。 */
const APART = ['diagrams', 'scratch'];

/** ディレクトリの下のファイルの、拡張子（.svelte・.ts・.test.ts）を除いた名前。 */
function names(dir: string): string[] {
  return [
    ...new Set(readdirSync(join(import.meta.dir, dir)).map(f => f.replace(/(\.test)?\.(svelte|ts)$/, ''))),
  ].sort();
}

/** ビューアを作る場所と、そこから引いてよい場所。入口は全部、実験の画面と書き物は自分と lib/ だけ、lib/ は自分だけ。 */
const PLACES: Record<string, string[]> = {
  'viewer.svelte': ['experiments/experiments.svelte', 'reports/', 'lib/'],
  'experiments/experiments.svelte': ['experiments/runs/', 'lib/'],
  'experiments/runs/': ['experiments/runs/', 'lib/'],
  'reports/': ['reports/', 'lib/'],
  'lib/': ['lib/'],
};

/** 場所 place の、テストでない .ts と .svelte と svx の report の絶対パス（作業場は除く）。 */
function sources(place: string): string[] {
  const path = join(import.meta.dir, place);
  if (!place.endsWith('/')) return [path];
  return readdirSync(path, { recursive: true, withFileTypes: true })
    .filter(e => e.isFile() && /\.(svelte|ts|svx)$/.test(e.name) && !e.name.endsWith('.test.ts'))
    .filter(e => !e.parentPath.startsWith(join(REPORTS, 'scratch')))
    .map(e => join(e.parentPath, e.name));
}

/** svx の report と Svelte のページを束ねるまとまり：reports/ の直下で、直下の report の図のディレクトリでなく、svx か Svelte を持つディレクトリ。 */
const groups = () =>
  readdirSync(REPORTS, { withFileTypes: true })
    .filter(
      e =>
        e.isDirectory() &&
        !APART.includes(e.name) &&
        !existsSync(join(REPORTS, `${e.name}.svx`)) &&
        !existsSync(join(REPORTS, `${e.name}.svelte`)) &&
        readdirSync(join(REPORTS, e.name)).some(f => /\.(svx|svelte)$/.test(f)),
    )
    .map(e => e.name);

/** まとまりの中の、拡張子 ext のファイルの reports/ からのパス（拡張子なし）。 */
const groupedOf = (ext: string) =>
  groups().flatMap(g =>
    readdirSync(join(REPORTS, g))
      .filter(f => f.endsWith(ext))
      .map(f => `${g}/${f.slice(0, -ext.length)}`),
  );

/** 拡張子 ext の report の、reports/ からのパス（拡張子なし）。まとまりの中も数える。 */
const reportsOf = (ext: string) => [
  ...readdirSync(REPORTS)
    .filter(f => f.endsWith(ext))
    .map(f => f.slice(0, -ext.length)),
  ...groupedOf(ext),
];

/** Svelte のページの、reports/ からのパス（拡張子なし）。 */
const pages = () => reportsOf('.svelte');

test('experiments/ holds only the declaration (config/, schema/, resolve.ts, resolved/), the way to the machine (remote.sh) and the experiment page with its parts runs/', () => {
  const entries = readdirSync(join(import.meta.dir, 'experiments')).filter(name => name !== '.DS_Store');
  expect(entries.sort()).toEqual([
    'config',
    'experiments.svelte',
    'remote.sh',
    'resolve.test.ts',
    'resolve.ts',
    'resolved',
    'runs',
    'schema',
  ]);
});

test('reports/ holds Markdown reports, Svelte pages, their directories, one level of groups of them and the shared diagrams/ only (besides the scratch/ outside Git)', () => {
  const svx = [...reportsOf('.svx'), ...pages()];
  for (const entry of readdirSync(REPORTS, { withFileTypes: true }).filter(
    e => e.name !== '.DS_Store' && !APART.includes(e.name),
  )) {
    if (entry.isDirectory() && groups().includes(entry.name)) {
      for (const inner of readdirSync(join(REPORTS, entry.name), { withFileTypes: true }).filter(
        e => e.name !== '.DS_Store',
      )) {
        const at = `${entry.name}/${inner.name}`;
        if (inner.isDirectory())
          expect(svx, `reports/${at}/ は svx の report か Svelte のページの図と計算でない`).toContain(at);
        else
          expect(inner.name, `reports/${at} は svx の report でも Svelte のページでもない`).toMatch(/\.(svx|svelte)$/);
      }
    } else if (entry.isDirectory())
      expect(svx, `reports/${entry.name}/ は svx の report か Svelte のページの図と計算でない`).toContain(entry.name);
    else expect(entry.name, `reports/${entry.name} は report でない`).toMatch(/\.(svelte|svx)$/);
  }
});

test('experiments, Svelte pages and Markdown reports have different names, so the # of the URL opens one thing', () => {
  const all = [
    ...PLANS.experiments.map(e => e.id),
    ...reportsOf('.svx').map(p => p.split('/').at(-1)!),
    ...pages().map(p => p.split('/').at(-1)!),
    ...groups(),
    'all',
  ];
  expect(all.filter((n, i) => all.indexOf(n) !== i)).toEqual([]);
});

test('each Svelte page says what it shows in its module page', () => {
  for (const name of pages()) {
    const source = readFileSync(join(REPORTS, `${name}.svelte`), 'utf8');
    expect(source, `reports/${name}.svelte が module で page を出さない`).toMatch(
      /export const page: Page = \{\s*description: '[^']+'/,
    );
  }
});

test('each Markdown report says what it shows in the description of its frontmatter', () => {
  for (const name of reportsOf('.svx')) {
    const [front] = parseAllDocuments(readFileSync(join(REPORTS, `${name}.svx`), 'utf8').split(/^---$/m)[1] ?? '').map(
      d => d.toJS() as { description?: unknown },
    );
    expect(
      typeof front?.description === 'string' && front.description !== '',
      `reports/${name}.svx の frontmatter に description が無い`,
    ).toBe(true);
  }
});

test('lib/ holds only the directories app/ (the invisible machinery) and draw/ (the drawing parts)', () => {
  const entries = readdirSync(join(import.meta.dir, 'lib'), { withFileTypes: true }).filter(
    e => e.name !== '.DS_Store',
  );
  expect(
    entries.filter(e => !e.isDirectory()).map(e => e.name),
    'lib/ の直下にファイルを置かない',
  ).toEqual([]);
  expect(entries.map(e => e.name).sort()).toEqual(['app', 'draw']);
});

test('experiments/runs/ holds the parts of the experiment page, named after the screens of the API (compare, inputs, model, bench)', () => {
  for (const name of names('experiments/runs')) expect(SCREENS, `experiments/runs/${name} は画面の口の名前でない`).toContain(name);
});

/** ビューアの外で引いてよいもの：口の型（shared/api.ts と画面ごとの shared/api/<画面>.ts）と、元のモデルの物理定数（その場で計算する図が使う）。 */
const OPEN = (path: string) =>
  path === 'shared/api.ts' ||
  /^shared\/api\/[^/]+\.ts$/.test(path) ||
  /^remote\/neurosurrogate\/physics\/[^/]+\.json$/.test(path);

test('the experiment page and reports/ do not use each other, both use lib/, the page does not read the declaration, and only the API types, the physical constants and the packages of local/package.json come from outside', () => {
  const crossing: string[] = [];
  for (const [place, allowed] of Object.entries(PLACES)) {
    for (const file of sources(place)) {
      const at = relative(import.meta.dir, file);
      for (const [, path] of readFileSync(file, 'utf8').matchAll(/(?:from |import\()'([^']+)'/g)) {
        if (path.startsWith('.')) {
          const target = resolve(dirname(file), path);
          const inside = allowed.some(a => relative(import.meta.dir, target).startsWith(a));
          if (!inside && !OPEN(relative(CODE, target))) crossing.push(`${at} → ${relative(CODE, target)}`);
          continue;
        }
        const name = path.startsWith('@') ? path.split('/').slice(0, 2).join('/') : path.split('/')[0]!;
        if (!/^(node|bun):/.test(name) && !DEPENDENCIES.includes(name)) crossing.push(`${at} → ${path}`);
      }
    }
  }
  expect(crossing).toEqual([]);
});
