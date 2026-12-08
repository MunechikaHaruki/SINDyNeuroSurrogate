// 読み上げの、エンジンを呼ばない部分の検査：文の分け方、読みの置き換え、長さ。
import { expect, test } from 'bun:test';
import { paced, secondsOf, sentences, spoken } from './voice.ts';

test('原稿は文ごとに分け、文の途中の改行は詰める', () => {
  const texts = (script: string) => sentences(script).map(s => s.text);
  expect(texts('\n膜電位を\n  再現します。なぜか？\nTraub model を使います\n')).toEqual([
    '膜電位を再現します。',
    'なぜか？',
    'Traub modelを使います',
  ]);
  expect(texts(' \n ')).toEqual([]);
  expect(texts('見出し\n\n「本当か？」と聞く。「そうだ。」\n\n……。')).toEqual(['見出し', '「本当か？」', 'と聞く。', '「そうだ。」']);
});

test('文の位置は、原稿の中のその文を指す', () => {
  const script = '\n 一つ目の\n文。 二つ目。\n';
  expect(sentences(script).map(s => script.slice(s.start, s.end))).toEqual(['一つ目の\n文。', '二つ目。']);
});

test('読みは長い語から置き換える', () => {
  expect(spoken('SINDyとSINDy-PI', { SINDy: 'シンディ', 'SINDy-PI': 'シンディピーアイ' })).toBe('シンディとシンディピーアイ');
});

test('長さは前後の無音と間を足し、話速で割る', () => {
  const mora = { consonant_length: 0.1, vowel_length: 0.2 };
  const pause = { consonant_length: null, vowel_length: 0.4 };
  const query = { accent_phrases: [{ moras: [mora, mora], pause_mora: pause }], speedScale: 2, prePhonemeLength: 0.1, postPhonemeLength: 0.1 };
  expect(secondsOf(query)).toBeCloseTo(0.6);
});

test('速さは声だけを縮め、文の間の休みは指定した秒のまま', () => {
  const moras = [{ consonant_length: null, vowel_length: 3 }];
  const query = { accent_phrases: [{ moras, pause_mora: null }], speedScale: 1, prePhonemeLength: 0.1, postPhonemeLength: 0.1 };
  expect(secondsOf(paced(query, { speed: 1.5, pause: 0.6 }))).toBeCloseTo(2 + 0.6);
});
