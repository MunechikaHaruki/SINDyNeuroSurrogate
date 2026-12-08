// spec を回す。計算する機械の上の段取りの入口で、手元の local/cli.ts run がこれを使う。
//   bun remote/run-spec.ts run <resolved/ の下のパス>...   その spec を回す
//   … list                                                      完成した run の一覧（--runs <dir> で置き場を変えられる）
// resolved/ の spec を読み、指す run（学習の入力の元のモデル・学習器・モデル）と（評価なら）同じ入力の元のモデルを先に用意してから、
// Python の計算の入口（neurosurrogate/run.py）を起こして置き場を埋める。置き場があれば回さず、終了コードで置換できない組と、別のプロセスが回している run を見分ける。
import { createHash } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Spec } from '../shared/spec.ts';
import {
  dirOf,
  PROJECT,
  PYTHON,
  resolvedDir,
  RUNS,
  running,
  scan,
  specAt,
  unreplaceableMark,
} from './run/places.ts';

/** resolved/ の spec を 1 つ回す。指す run（学習器なら学習の入力の元のモデル、モデルなら学習器、評価と GPU の実測ならモデル）を先に用意し、評価は同じ入力の元のモデルも先に回す。名前はパスから .json を除いたもの。 */
export function runSpec(runs: string, path: string): void {
  const spec = specAt(path);
  const name = path.replace(/\.json$/, '');
  for (const id of pointsTo(spec)) need(runs, id);
  if (spec.kind === 'sim' && spec.model !== null) ensure(runs, { ...spec, model: null }, `${name} の元のモデル`);
  if (ensure(runs, spec, name) === undefined) console.log(`${name}: 置換できないので回さない`);
}

/** spec が指す run の置き場（runs/ の下のパス）。学習器は学習の入力の元のモデルを（学習しない KAM は何も指さない）、モデルは学習器を、評価と GPU の実測はモデルを指す。 */
function pointsTo(spec: Spec): string[] {
  if (spec.kind === 'part') return spec.input === undefined ? [] : [`inputs/${spec.input}/original`];
  if (spec.kind === 'model') return spec.parts.map(h => `parts/${h}`);
  if ((spec.kind === 'sim' || spec.kind === 'bench') && spec.model !== null) return [`models/${spec.model.surrogate}`];
  return [];
}

/** 置き場の run を、それが指す run から順に用意する。 */
function need(runs: string, id: string): void {
  const found = specOf(id);
  for (const pointed of pointsTo(found.spec)) need(runs, pointed);
  ensure(runs, found.spec, found.path.replace(/\.json$/, ''));
}

/** 指される spec の置き場（resolved/<実験>/ の下）：学習器 parts/、モデル models/、元のモデル sim/<系列>/original/<点>.json。 */
function pointable(parent: string): boolean {
  return ['parts', 'models', 'original'].includes(basename(parent));
}

/** 置き場（runs/ の下のパス）→ resolved/ の spec.json（学習の入力の元のモデル・学習器・モデルのどれか）。 */
function specOf(id: string): { path: string; spec: Spec } {
  const dir = resolvedDir();
  for (const entry of readdirSync(dir, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile() || !pointable(entry.parentPath)) continue;
    const path = relative(dir, join(entry.parentPath, entry.name));
    const spec = specAt(path);
    if (dirOf(spec) === id) return { path, spec };
  }
  throw new Error(`${id} の spec が resolved/ に無い`);
}

const REPO = fileURLToPath(new URL('..', import.meta.url));
/** run.py が「置換できない」で返す終了コード */
const NOT_REPLACEABLE = 3;
/** run.py が「同じ run を別のプロセスが回している」で返す終了コード */
const RUNNING = 4;

/** 回すコードの版。計算する機械へ送ったコード（.git が無い）は local/experiments/remote.sh が .code-version に書き、手元では git から組む。書きかけなら差分（未追跡のファイルは名前と中身）のハッシュを足す。 */
function codeVersion(): string {
  const sent = join(REPO, '.code-version');
  if (!existsSync(join(REPO, '.git')) && existsSync(sent)) return readFileSync(sent, 'utf8').trim();
  const git = (...args: string[]) => Bun.spawnSync(['git', ...args], { cwd: REPO }).stdout.toString();
  const head = git('rev-parse', '--short=12', 'HEAD').trim();
  let diff = git('diff', 'HEAD');
  for (const file of git('ls-files', '-z', '--others', '--exclude-standard').split('\0').filter(Boolean))
    diff += `${file}\n${readFileSync(join(REPO, file), 'utf8')}`;
  return diff === '' ? head : `${head}+${createHash('sha1').update(diff).digest('hex').slice(0, 12)}`;
}

/** spec の run を用意して置き場（runs/ の下のパス）を返す。あれば回さない。置換できなければ undefined。 */
function ensure(runs: string, spec: Spec, name: string): string | undefined {
  const id = dirOf(spec);
  const root = join(runs, id);
  if (existsSync(unreplaceableMark(runs, id))) return undefined;
  if (existsSync(root)) {
    console.log(`${id} ${name}: 回してある`);
    return id;
  }
  if (spec.kind === 'sim') {
    mkdirSync(dirname(root), { recursive: true });
    writeFileSync(join(dirname(root), 'input.json'), JSON.stringify(spec.input, null, 2));
  }
  const file = join(mkdtempSync(join(tmpdir(), 'spec-')), 'spec.json');
  writeFileSync(file, JSON.stringify(spec, null, 2));
  console.log(`${id} ${name}: 回す`);
  // GPU の実測は子プロセスが GPU を使うので、呼び出し元は VRAM を先取りしない
  const preallocate = spec.kind === 'bench' ? { XLA_PYTHON_CLIENT_PREALLOCATE: 'false' } : {};
  const env = {
    ...process.env,
    JAX_PLATFORMS: spec.device === 'gpu' ? 'cuda,cpu' : 'cpu',
    SINDY_CODE: codeVersion(),
    ...preallocate,
  };
  const { exitCode } = Bun.spawnSync([...PYTHON, '-m', 'neurosurrogate.run', file, root, '--name', name], {
    cwd: PROJECT,
    env,
    stdio: ['inherit', 'inherit', 'inherit'],
  });
  if (exitCode === NOT_REPLACEABLE) {
    writeFileSync(unreplaceableMark(runs, id), '');
    return undefined;
  }
  if (exitCode === RUNNING) {
    // 別の段取りが同じ run を回している（元のモデルを共有する二つの評価など）。終わるのを待って使う。
    console.log(`${id} ${name}: 別のプロセスが回しているので待つ`);
    while (!existsSync(root) && running(join(runs, `${id}.partial`))) Bun.sleepSync(5000);
    return ensure(runs, spec, name);
  }
  if (exitCode !== 0) throw new Error(`${id} ${name}: run.py が ${exitCode} で落ちた`);
  return id;
}

// ---- 画面から起こした仕事

// ---- CLI

/** 引数から `--名前 値` を抜き出す。無ければ undefined。 */
function option(argv: string[], flag: string): string | undefined {
  const at = argv.indexOf(flag);
  return at >= 0 ? argv.splice(at, 2)[1] : undefined;
}

function main(argv: string[]): void {
  const dir = option(argv, '--runs');
  command(dir ? resolve(dir) : RUNS, argv);
}

function command(runs: string, argv: string[]): void {
  const [name, ...rest] = argv;
  if (name === 'run') for (const path of rest) runSpec(runs, path);
  else if (name === 'list')
    for (const e of scan(runs)) console.log(`${e.id} ${e.kind.padEnd(8)} ${e.created} ${e.name}`);
  else console.log('run <resolved/ の下のパス>... | list');
}

if (import.meta.main) main(process.argv.slice(2));
