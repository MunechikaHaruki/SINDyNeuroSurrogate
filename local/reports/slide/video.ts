// 研究報告のスライド（../slide.svx）を、原稿の読み上げと焼き込んだ字幕の付いた動画（MP4）に綴じる。人に渡すためのもの。
// 進み方は画面の読み上げ（../../lib/draw/deck.svelte）と同じ：原稿の無いスライドは SILENT 秒見せ、めくったら flip 秒置いてから 1 文ずつ読む。
// スライドの絵は ./export.ts と同じ撮り方、声は手元の VOICEVOX（../../lib/app/voice.ts）、綴じるのは ffmpeg。起こすのはエージェントの入口 ../../cli.ts の video。
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright-core';
import { narrator, sentences } from '../../lib/app/voice.ts';
import { capture } from './export.ts';
import { readScript } from './script.ts';

/** 原稿の無いスライドを見せる長さ [s]（画面の読み上げと同じ）。 */
const SILENT = 2;
/** 動画の大きさ [px] と、下に置く字幕の帯の高さ（画面の読み上げの 14vh と 3.4vh に合わせる）。 */
const FRAME = { width: 1920, height: 1080 };
const CAPTION = Math.round(FRAME.height * 0.14);
const FONT = Math.round(FRAME.height * 0.034);

/** 途中のコマと音（Git の外）と、書き出す動画（人に渡すものなので、手元の Downloads）。 */
const WORK = join(import.meta.dirname, 'out/video');
const MP4 = join(homedir(), 'Downloads/slide.mp4');

/** 1 コマ：何枚目のスライドに、どの字幕を、何秒出すか。 */
type Shot = { at: number; caption: string; seconds: number };

/** WAV の形と、音の中身（PCM）。 */
type Wave = { format: Buffer; rate: number; bytesPerSecond: number; pcm: Buffer };

/** WAV を fmt と data の塊に分ける。 */
function parseWave(bytes: ArrayBuffer): Wave {
  const buffer = Buffer.from(bytes);
  let format: Buffer | undefined;
  let pcm: Buffer | undefined;
  for (let at = 12; at + 8 <= buffer.length;) {
    const id = buffer.toString('ascii', at, at + 4);
    const size = buffer.readUInt32LE(at + 4);
    const body = buffer.subarray(at + 8, at + 8 + size);
    if (id === 'fmt ') format = body;
    if (id === 'data') pcm = body;
    at += 8 + size + (size % 2);
  }
  if (!format || !pcm) throw new Error('VOICEVOX の音が WAV として読めない');
  return { format, rate: format.readUInt32LE(4), bytesPerSecond: format.readUInt32LE(8), pcm };
}

/** fmt の塊と PCM から WAV を組む。 */
function buildWave(format: Buffer, pcm: Buffer): Buffer {
  const head = Buffer.alloc(12);
  head.write('RIFF', 0, 'ascii');
  head.writeUInt32LE(4 + 8 + format.length + 8 + pcm.length, 4);
  head.write('WAVE', 8, 'ascii');
  const chunk = (id: string, body: Buffer) => {
    const h = Buffer.alloc(8);
    h.write(id, 0, 'ascii');
    h.writeUInt32LE(body.length, 4);
    return Buffer.concat([h, body]);
  };
  return Buffer.concat([head, chunk('fmt ', format), chunk('data', pcm)]);
}

/** 原稿を読んで、コマの並びと、つないだ音を作る。 */
async function narrate(svx: string): Promise<{ shots: Shot[]; audio: Buffer }> {
  const { scripts, voice } = readScript(readFileSync(svx, 'utf8'));
  if (!voice) throw new Error('slide.svx の frontmatter に voice が無い');
  const reader = narrator(voice);
  const shots: Shot[] = [];
  const parts: (Wave | number)[] = [];
  for (const [at, script] of scripts.entries()) {
    const lines = sentences(script);
    const rest = lines.length === 0 ? SILENT : at === 0 ? 0 : reader.flip;
    if (rest > 0) {
      shots.push({ at, caption: '', seconds: rest });
      parts.push(rest);
    }
    for (const { text } of lines) {
      const wave = parseWave(await reader.wave(text));
      shots.push({ at, caption: text, seconds: wave.pcm.length / wave.bytesPerSecond });
      parts.push(wave);
    }
  }
  const first = parts.find((p): p is Wave => typeof p !== 'number');
  if (!first) throw new Error('原稿が 1 文も無い');
  const block = first.format.readUInt16LE(12);
  const pcm = parts.map(p => {
    if (typeof p !== 'number') return p.pcm;
    return Buffer.alloc(Math.round((p * first.bytesPerSecond) / block) * block);
  });
  return { shots, audio: buildWave(first.format, Buffer.concat(pcm)) };
}

const escape = (text: string) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

/** スライドの絵の下に字幕の帯を付けた 1 コマを、ブラウザで組んで撮る。 */
async function frames(slides: Buffer[], shots: Shot[]): Promise<string[]> {
  const browser = await chromium.launch({ channel: 'chrome' });
  try {
    const page = await browser.newPage({ viewport: FRAME });
    const width = Math.min(FRAME.width, Math.floor(((FRAME.height - CAPTION) * 16) / 9));
    const files: string[] = [];
    /** 同じスライドと字幕のコマは撮り直さない。 */
    const made = new Map<string, string>();
    for (const shot of shots) {
      const key = `${shot.at}\n${shot.caption}`;
      let file = made.get(key);
      if (!file) {
        const image = `data:image/png;base64,${slides[shot.at]!.toString('base64')}`;
        await page.setContent(`<!doctype html><html><body style="margin:0;width:${FRAME.width}px;height:${FRAME.height}px;background:#111;display:flex;flex-direction:column;align-items:center;justify-content:center;font-family:'Hiragino Sans',sans-serif">
<img src="${image}" style="width:${width}px;display:block">
<p style="box-sizing:border-box;width:100%;height:${CAPTION}px;margin:0;padding:0 ${Math.round(FRAME.width * 0.04)}px;display:flex;align-items:center;justify-content:center;color:white;font-size:${FONT}px;line-height:1.5;text-align:center">${escape(shot.caption)}</p>
</body></html>`);
        file = join(WORK, `frame-${String(made.size).padStart(4, '0')}.png`);
        await page.screenshot({ path: file });
        made.set(key, file);
      }
      files.push(file);
    }
    return files;
  } finally {
    await browser.close();
  }
}

/** スライドを開いた URL から動画を書き出し、長さと置き場の文を返す。 */
export async function exportVideo(url: string): Promise<string> {
  rmSync(WORK, { recursive: true, force: true });
  mkdirSync(WORK, { recursive: true });
  const { shots, audio } = await narrate(join(import.meta.dirname, '../slide.svx'));
  const slides = await capture(url);
  const files = await frames(slides, shots);
  writeFileSync(join(WORK, 'audio.wav'), audio);
  // ffmpeg の concat は、最後のコマの長さを読ませるために最後のファイルをもう一度書く
  const list = [
    ...shots.flatMap((shot, i) => [`file '${files[i]}'`, `duration ${shot.seconds.toFixed(4)}`]),
    `file '${files.at(-1)}'`,
  ];
  writeFileSync(join(WORK, 'frames.txt'), `${list.join('\n')}\n`);
  const ffmpeg = spawnSync(
    'ffmpeg',
    [
      '-y',
      '-loglevel',
      'error',
      '-f',
      'concat',
      '-safe',
      '0',
      '-i',
      join(WORK, 'frames.txt'),
      '-i',
      join(WORK, 'audio.wav'),
      '-vf',
      'fps=30,format=yuv420p',
      '-c:v',
      'libx264',
      '-crf',
      '18',
      '-c:a',
      'aac',
      '-b:a',
      '160k',
      '-shortest',
      MP4,
    ],
    { stdio: ['ignore', 'inherit', 'pipe'], encoding: 'utf8' },
  );
  if (ffmpeg.error) throw new Error(`ffmpeg を起こせない（入っているか確かめる）：${ffmpeg.error.message}`);
  if (ffmpeg.status !== 0) throw new Error(`ffmpeg が落ちた：${ffmpeg.stderr}`);
  const seconds = shots.reduce((sum, s) => sum + s.seconds, 0);
  return `${slides.length} 枚、${Math.floor(seconds / 60)} 分 ${Math.round(seconds % 60)} 秒を ${MP4} に書いた`;
}
