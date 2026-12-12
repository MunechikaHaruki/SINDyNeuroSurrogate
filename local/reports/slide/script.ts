// スライドの svx の原稿（<aside>）と声の設定（frontmatter の voice）を、画面から読み書きする処理。ほかの所は 1 字も変えない。
// 何枚目かの数え方は ../../lib/draw/deck.svelte と同じ（--- だけの行で区切り、空の区切りは数えない）。
import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { parseDocument } from 'yaml';
import { z } from 'zod';
import type { Written } from '../../lib/app/script.ts';
import type { Voice } from '../../lib/app/voice.ts';

const REPORTS = resolve(import.meta.dirname, '..');
const Name = z.string().regex(/^[\w-]+$/);
const Word = z.string().trim().min(1);
/** 声の設定の範囲。速さは VOICEVOX が受ける範囲。 */
const VoiceShape = z.strictObject({
  speaker: Word,
  style: Word,
  speed: z.number().min(0.5).max(2),
  pause: z.number().min(0).max(10),
  slidePause: z.number().min(0).max(10),
  readings: z.record(Word, Word).optional(),
});
const ChangeShape = z.union([
  z.strictObject({ name: Name, at: z.int().min(0), from: z.string(), to: z.string() }),
  z.strictObject({ name: Name, voice: VoiceShape }),
]);

const ASIDE = /<aside>\s*([\s\S]*?)\s*<\/aside>/;
/** 話すときの要点。原稿とは別の <aside class="points"> の箇条書きで、画面からは書き換えない。 */
const POINTS = /<aside class="points">\s*([\s\S]*?)\s*<\/aside>/;

/** スライド 1 枚の要点（箇条書きの行）。無ければ空。 */
function pointsOf(part: string): string[] {
  return (POINTS.exec(part)?.[1] ?? '').split('\n').flatMap(line => /^\s*-\s+(.+)$/.exec(line)?.[1]?.trim() ?? []);
}

/** svx を --- だけの行で割る。parts[1] が frontmatter、slides は中身のあるスライドの parts での番号。 */
function cut(source: string): { parts: string[]; slides: number[] } {
  const parts = source.split(/^---$/m);
  return { parts, slides: parts.flatMap((part, i) => (i >= 2 && part.trim() !== '' ? [i] : [])) };
}

/** svx の今の原稿と声の設定。 */
export function readScript(source: string): Written {
  const { parts, slides } = cut(source);
  const { voice } = z.object({ voice: VoiceShape.optional() }).parse(parseDocument(parts[1]!).toJS());
  return { scripts: slides.map(i => ASIDE.exec(parts[i]!)?.[1] ?? ''), voice };
}

/** svx の要点を、スライドの順に。 */
export function readPoints(source: string): string[][] {
  const { parts, slides } = cut(source);
  return slides.map(i => pointsOf(parts[i]!));
}

/** 原稿を人に読んでもらうための文字（1 枚ごとに番号と見出し、要点があれば「・」で並べて空行、その下に原稿。原稿の無いスライドは「（原稿なし）」）。 */
export function plainScript(source: string): string {
  const { parts, slides } = cut(source);
  const blocks = slides.map((i, at) => {
    const title = /^#{1,2}\s+(.+)$/m.exec(parts[i]!)?.[1]?.trim() ?? '';
    const points = pointsOf(parts[i]!).map(point => `・${point}`);
    const text = ASIDE.exec(parts[i]!)?.[1]?.trim() ?? '';
    return [
      `[${at + 1} / ${slides.length}] ${title}`,
      ...(points.length > 0 ? [...points, ''] : []),
      text || '（原稿なし）',
    ].join('\n');
  });
  return `${blocks.join('\n\n')}\n`;
}

/** at 枚目の原稿を from から to にした svx。to が空なら <aside> ごと消す。 */
export function withScript(source: string, at: number, from: string, to: string): string {
  const text = to.trim();
  if (/[<>{}]|^\s*---\s*$/m.test(text)) throw new Error('原稿に < > { } と、--- だけの行は書けない');
  const { parts, slides } = cut(source);
  const i = slides[at];
  if (i === undefined) throw new Error(`${at + 1} 枚目が無い`);
  const part = parts[i]!;
  if ((ASIDE.exec(part)?.[1] ?? '') !== from.trim())
    throw new Error(`${at + 1} 枚目の原稿が、ファイルの側でも変わっている。書いた文を控えてから画面を読み直す`);
  const aside = text && `<aside>\n\n${text}\n\n</aside>`;
  if (ASIDE.test(part))
    parts[i] = aside ? part.replace(ASIDE, () => aside) : `${part.replace(ASIDE, '').trimEnd()}\n\n`;
  else if (aside) parts[i] = `${part.trimEnd()}\n\n${aside}\n\n`;
  return `${parts.join('---').trimEnd()}\n`;
}

/** 声の設定を替えた svx。変わった欄だけを書き、YAML のコメントは残す。 */
export function withVoice(source: string, voice: Voice): string {
  const { parts } = cut(source);
  const matter = parseDocument(parts[1]!);
  const before = (matter.toJS() as { voice?: Record<string, unknown> }).voice ?? {};
  for (const [key, value] of Object.entries(voice))
    if (!isDeepStrictEqual(before[key], value))
      matter.setIn(['voice', key], typeof value === 'object' ? matter.createNode(value) : value);
  if (Object.keys(voice.readings ?? {}).length === 0) matter.deleteIn(['voice', 'readings']);
  parts[1] = `\n${matter.toString({ lineWidth: 0 })}`;
  return parts.join('---');
}

const fileOf = (name: string | null) => join(REPORTS, `${Name.parse(name)}.svx`);

/** report のファイルの、今の原稿と声の設定。 */
export const readReport = (name: string | null): Written => readScript(readFileSync(fileOf(name), 'utf8'));

/** 画面からの書き換え（../../lib/app/script.ts の Change）をファイルに書く。before は書く直前に、ファイルと新しい中身を受け取る。 */
export function rewriteReport(request: unknown, before: (file: string, source: string) => void = () => {}): Written {
  const change = ChangeShape.parse(request);
  const file = fileOf(change.name);
  const source = readFileSync(file, 'utf8');
  const next =
    'voice' in change ? withVoice(source, change.voice) : withScript(source, change.at, change.from, change.to);
  if (next !== source) {
    before(file, next);
    writeFileSync(file, next);
  }
  return readScript(next);
}
