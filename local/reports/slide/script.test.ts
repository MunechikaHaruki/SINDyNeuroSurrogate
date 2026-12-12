// 原稿と声の設定の書き戻しの検査：書いたものが読め、ほかの所は変わらない。
import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { plainScript, readPoints, readScript, withScript, withVoice } from './script.ts';

const VOICE = {
  speaker: '誰か',
  style: '普通',
  speed: 1,
  pause: 0.5,
  slidePause: 1.5,
  readings: { 'dz/dt': 'ディーゼット' },
};
const SOURCE = `---
description: "題。--- で区切る"
slides: true
voice:
  speaker: 誰か
  style: 普通
  speed: 1.0 # 速さ
  pause: 0.5
  slidePause: 1.5
  readings:
    dz/dt: ディーゼット
---

# 表紙

<aside>

一文目。
二文目。

</aside>

---

## 中身

- 点

---

## 最後
`;

test('原稿はスライドの順に読み、無ければ空', () => {
  expect(readScript(SOURCE)).toEqual({ scripts: ['一文目。\n二文目。', '', ''], voice: VOICE });
});

test('直す・足す・消すが読み戻せ、足して消せば元に戻る', () => {
  const edited = withScript(SOURCE, 0, '一文目。\n二文目。', '$& 直した。');
  expect(edited).toBe(SOURCE.replace('一文目。\n二文目。', () => '$& 直した。'));
  for (const at of [1, 2]) {
    const added = withScript(SOURCE, at, '', '足した。\n\n段落。\n');
    expect(readScript(added).scripts[at]).toBe('足した。\n\n段落。');
    expect(withScript(added, at, '足した。\n\n段落。', '')).toBe(SOURCE);
  }
});

test('ファイルの側が変わっていたら断り、svx を壊す字も断る', () => {
  expect(() => withScript(SOURCE, 0, '古い。', '新しい。')).toThrow('ファイルの側');
  for (const bad of ['</aside>', '{x}', '前\n---\n後'])
    expect(() => withScript(SOURCE, 1, '', bad)).toThrow('書けない');
});

test('声の設定は変えた欄だけを書き、コメントを残す', () => {
  expect(withVoice(SOURCE, VOICE)).toBe(SOURCE);
  expect(withVoice(SOURCE, { ...VOICE, speed: 1.2 })).toBe(SOURCE.replace('speed: 1.0 ', 'speed: 1.2 '));
  const readings = { 'dz/dt': 'ディーゼット', SINDy: 'シンディ' };
  expect(readScript(withVoice(SOURCE, { ...VOICE, readings })).voice?.readings).toEqual(readings);
  expect(withVoice(SOURCE, { ...VOICE, readings: {} })).not.toContain('readings');
});

test('今のスライドも、同じ設定を書けば 1 字も変わらない', () => {
  const real = readFileSync(join(import.meta.dir, '../slide.svx'), 'utf8');
  expect(withVoice(real, readScript(real).voice!)).toBe(real);
});

test('原稿を、番号と見出しの付いた文字にする', () => {
  expect(plainScript(SOURCE)).toBe(
    '[1 / 3] 表紙\n一文目。\n二文目。\n\n[2 / 3] 中身\n（原稿なし）\n\n[3 / 3] 最後\n（原稿なし）\n',
  );
});

/** 2 枚目に要点を足した svx。 */
const WITH_POINTS = SOURCE.replace('- 点\n', '- 点\n\n<aside class="points">\n\n- 一つ目\n- 二つ目\n\n</aside>\n');

test('要点は原稿と別に読み、原稿の読み書きは要点に触らない', () => {
  expect(readPoints(WITH_POINTS)).toEqual([[], ['一つ目', '二つ目'], []]);
  expect(readScript(WITH_POINTS).scripts).toEqual(readScript(SOURCE).scripts);
  const added = withScript(WITH_POINTS, 1, '', '足した。');
  expect(readPoints(added)).toEqual(readPoints(WITH_POINTS));
  expect(readScript(added).scripts[1]).toBe('足した。');
  expect(plainScript(WITH_POINTS)).toContain('[2 / 3] 中身\n・一つ目\n・二つ目\n\n（原稿なし）');
});

test('今のスライドの要点は 1 枚に 3 つまでで、文にしない語句だけ', () => {
  const real = readFileSync(join(import.meta.dir, '../slide.svx'), 'utf8');
  const broken = readPoints(real).flatMap((points, at) => [
    ...(points.length > 3 ? [`${at + 1} 枚目に ${points.length} つ`] : []),
    ...points.filter(point => point.length > 30 || point.includes('。')).map(point => `${at + 1} 枚目「${point}」`),
  ]);
  expect(broken).toEqual([]);
});
