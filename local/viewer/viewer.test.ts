// ビューアの置き方の検査：ディレクトリは実験のページの部品 runs/、report の reports/、画面に出ない仕組みと描く部品の lib/（app/・draw/・diagrams/）だけ。実験と report の名前は URL の # で重ならず、
// Svelte の report は在る実験を読み、svx の report は道案内を持ち、実験のページの部品は画面の口の名前で、
// ビューアの外から引くのは口の型と元のモデルの物理定数と、local/package.json の依存だけ。
import { expect, test } from 'bun:test';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import type { Plans } from '../../shared/spec.ts';
import { parseAllDocuments } from 'yaml';
import type { Report } from './lib/app/report.ts';

/** 画面の口の名前（shared/api.ts の Api）。実験のページの部品 runs/ はこの名前だけを置く（口だけが使う部品は同じ名前のディレクトリ）。 */
const SCREENS = ['compare', 'inputs', 'model', 'bench'];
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

/** 固まる前の試作の作業場（Git の外）。ビューアの置き方の外に置く。 */
const SCRATCH = join(import.meta.dir, 'scratch');

/** ビューアの、テストでない .ts と .svelte と、svx の report（作業場は除く）。 */
function sources(): string[] {
  return readdirSync(import.meta.dir, { recursive: true, withFileTypes: true })
    .filter(
      e =>
        e.isFile() &&
        /\.(svelte|ts|svx)$/.test(e.name) &&
        !e.name.endsWith('.test.ts') &&
        !e.parentPath.startsWith(SCRATCH),
    )
    .map(e => join(e.parentPath, e.name));
}

/** svx の report と Svelte のページを束ねるまとまり：reports/ の直下で、直下の report の図のディレクトリでなく、svx か Svelte を持つディレクトリ。 */
const groups = () =>
  readdirSync(REPORTS, { withFileTypes: true })
    .filter(
      e =>
        e.isDirectory() &&
        !existsSync(join(REPORTS, `${e.name}.svx`)) &&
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

/** 拡張子 ext の report の、reports/ からのパス（拡張子なし）。svx はまとまりの中も数える。 */
const reportsOf = (ext: string) => [
  ...readdirSync(REPORTS)
    .filter(f => f.endsWith(ext))
    .map(f => f.slice(0, -ext.length)),
  ...(ext === '.svx' ? groupedOf('.svx') : []),
];

/** まとまりの中の Svelte のページの、reports/ からのパス（拡張子なし）。 */
const pages = () => groupedOf('.svelte');

/** Svelte の report の module の report。 */
function svelteReport(name: string): Report {
  const source = readFileSync(join(REPORTS, `${name}.svelte`), 'utf8');
  const start = source.indexOf('{', source.indexOf('export const report'));
  // 値は文字列と文字列の配列だけの object literal なので、そのまま評価して読む
  return new Function(`return ${source.slice(start, source.indexOf('};', start) + 1)}`)() as Report;
}

test('the directories are the parts of the experiment page runs/, the reports reports/ and the invisible machinery lib/ (besides the scratch/ outside Git)', () => {
  const dirs = readdirSync(import.meta.dir, { withFileTypes: true }).filter(
    e => e.isDirectory() && e.name !== 'scratch',
  );
  expect(dirs.map(e => e.name).sort()).toEqual(['lib', 'reports', 'runs']);
});

test('reports/ holds Svelte reports, Markdown reports, their figure directories and one level of groups of Markdown reports and Svelte pages only', () => {
  const svx = [...reportsOf('.svx'), ...pages()];
  for (const entry of readdirSync(REPORTS, { withFileTypes: true }).filter(e => e.name !== '.DS_Store')) {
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
      expect(svx, `reports/${entry.name}/ は svx の report の図と計算でない`).toContain(entry.name);
    else expect(entry.name, `reports/${entry.name} は report でない`).toMatch(/\.(svelte|svx)$/);
  }
});

test('experiments, Svelte reports and Markdown reports have different names, so the # of the URL opens one thing', () => {
  const all = [
    ...PLANS.experiments.map(e => e.id),
    ...reportsOf('.svelte'),
    ...reportsOf('.svx').map(p => p.split('/').at(-1)!),
    ...pages().map(p => p.split('/').at(-1)!),
    ...groups(),
    'all',
  ];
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

test('each Svelte page in a group says what it shows in its module page', () => {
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

test('lib/ holds only the directories app/ (the invisible machinery), draw/ (the drawing parts) and diagrams/ (the static diagrams)', () => {
  const entries = readdirSync(join(import.meta.dir, 'lib'), { withFileTypes: true }).filter(
    e => e.name !== '.DS_Store',
  );
  expect(
    entries.filter(e => !e.isDirectory()).map(e => e.name),
    'lib/ の直下にファイルを置かない',
  ).toEqual([]);
  expect(entries.map(e => e.name).sort()).toEqual(['app', 'diagrams', 'draw']);
});

test('runs/ holds the parts of the experiment page, named after the screens of the API (compare, inputs, model, bench)', () => {
  for (const name of names('runs')) expect(SCREENS, `runs/${name} は画面の口の名前でない`).toContain(name);
});

/** ビューアの外で引いてよいもの：口の型（shared/api.ts と画面ごとの shared/api/<画面>.ts）と、元のモデルの物理定数（その場で計算する図が使う）。 */
const OPEN = (path: string) =>
  path === 'shared/api.ts' ||
  /^shared\/api\/[^/]+\.ts$/.test(path) ||
  /^remote\/neurosurrogate\/physics\/[^/]+\.json$/.test(path);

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
