// 修論（./main.typ）を Typst で組み、./out/thesis.pdf に書く。画面（../thesis.svelte）の「組む」は、置いた画面の口を通してこれを呼ぶ。
// 原稿の ask（./api.typ）を集め、./data.json にまだ無い値だけを計算する機械の API から取って足す。全部持っていれば通信しないので、計算する機械が止まっていても組める。
// 表紙の題目・氏名・指導教員・所属は原稿に書かず、組むときに YAML のファイルで渡す。渡さなければ ?? のまま組む。組んだ PDF には名前が入るので Git に入れない。
//   bun local/viewer/reports/thesis/build.ts [--fresh]   SINDY_API に API、THESIS_META に表紙の YAML を渡す。--fresh は値を全部取り直す（run を回し直したとき）
import { execFile } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { promisify } from 'node:util';
import { parseAllDocuments } from 'yaml';
import type { Api } from '../../../../shared/api.ts';
import { direct } from '../../lib/app/api.ts';

/** 組み方。api は計算する機械の API（`http://<host>:8787`）、meta は表紙の情報の YAML のパス、fresh は値を全部取り直すか。 */
export type Build = { api?: string; meta?: string; fresh?: boolean };
/** 原稿の ask 1 つ。 */
type Ask = { op: keyof Api; body: never };

const HERE = import.meta.dirname;
const MAIN = join(HERE, 'main.typ');
const DATA = join(HERE, 'data.json');
/** 組んだ PDF。 */
export const PDF = join(HERE, 'out/thesis.pdf');
/** Typst が読める範囲。模式図（lib/diagrams/out/）を読むので、ビューアを根にする。 */
const ROOT = resolve(HERE, '../..');

/** typst を走らせて標準出力を返す。誤りは typst の文（どこの何が悪いか）で投げる。 */
async function typst(args: string[]): Promise<string> {
  try {
    const { stdout } = await promisify(execFile)('typst', args, { maxBuffer: 64 * 1024 * 1024 });
    return stdout;
  } catch (e) {
    throw new Error((e as { stderr?: string }).stderr || String(e));
  }
}

/** 値を、ask ごとに 1 行で書く（取り直して変わった ask が Git の差分の行に出る）。書き終えてから入れ替える。 */
function save(data: Record<string, unknown>): void {
  const lines: string[] = [];
  for (const key of Object.keys(data).sort()) lines.push(`${JSON.stringify(key)}: ${JSON.stringify(data[key])}`);
  writeFileSync(`${DATA}.partial`, `{\n${lines.join(',\n')}\n}\n`);
  renameSync(`${DATA}.partial`, DATA);
}

/** 原稿の ask のうち持っていない値を API から取って足す。1 つでも取れなければ、手元の値を変えずに投げる。 */
async function fetchData({ api, fresh = false }: Build): Promise<void> {
  const found = await typst(['eval', '--root', ROOT, '--input', 'pass=ask', '--in', MAIN, 'query(<ask>).map(it => it.value)']);
  const data: Record<string, unknown> = {};
  if (!fresh && existsSync(DATA)) Object.assign(data, JSON.parse(readFileSync(DATA, 'utf8')));
  let added = false;
  for (const { op, body } of JSON.parse(found) as Ask[]) {
    const key = op + JSON.stringify(body);
    if (key in data) continue;
    if (!api) throw new Error(`まだ取っていない値がある（${key}）。計算する機械の API を渡す`);
    data[key] = await direct(api)(op, body);
    added = true;
  }
  if (added || !existsSync(DATA)) save(data);
}

/** 表紙の情報の YAML（頭に frontmatter があれば除く）を JSON の文字にする。 */
function metaOf(path: string): string {
  return JSON.stringify(parseAllDocuments(readFileSync(path, 'utf8')).at(-1)!.toJS());
}

/** 値をそろえて PDF に組む。 */
export async function build(options: Build): Promise<void> {
  await fetchData(options);
  mkdirSync(join(HERE, 'out'), { recursive: true });
  const meta = options.meta ? ['--input', `meta=${metaOf(options.meta)}`] : [];
  await typst(['compile', '--root', ROOT, ...meta, MAIN, PDF]);
}

if (import.meta.main) {
  await build({ api: process.env.SINDY_API, meta: process.env.THESIS_META, fresh: process.argv.includes('--fresh') });
  console.log(PDF);
}
