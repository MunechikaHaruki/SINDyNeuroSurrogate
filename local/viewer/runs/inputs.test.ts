import { expect, test } from 'bun:test';
import type { InputsReply } from '../../../shared/api/inputs.ts';
import { gammaCurves, keepsGamma } from './inputs.ts';

const terms = (value: number) => ({ value, matched: 0, bins: 1, expected: 0, normalization: 1 });

test('the Γ curves put each column on the swept values, with null where the column or the original diverged', () => {
  const reply = {
    input: { values: [2, 10], points: ['a', 'b'] },
    columns: [{ model: 'm', method: 'kam', grouping: 'h+n', reduced: 1, runs: [] }],
    points: [{ lost: false }, { lost: false }],
    crossings: {
      m: [
        { count: [1, 1], gamma: terms(0.9), diverged: false },
        { count: [1, 1], gamma: terms(0.4), diverged: true },
      ],
    },
  } as unknown as InputsReply;
  expect(gammaCurves(reply).map(p => [p.x, p.gamma])).toEqual([
    [2, 0.9],
    [10, null],
  ]);
});

test('a column keeps Γ when every swept point reaches the bar, skipping points where neither fires and failing where the column diverged', () => {
  const reply = {
    input: { values: [0, 5, 10], points: ['a', 'b', 'c'] },
    points: [{ lost: false }, { lost: false }, { lost: false }],
    crossings: {
      good: [
        { gamma: null, diverged: false },
        { gamma: terms(0.95), diverged: false },
        { gamma: terms(0.92), diverged: false },
      ],
      weak: [
        { gamma: null, diverged: false },
        { gamma: terms(0.95), diverged: false },
        { gamma: terms(0.5), diverged: false },
      ],
      blown: [
        { gamma: null, diverged: false },
        { gamma: terms(0.95), diverged: false },
        { gamma: null, diverged: true },
      ],
    },
  } as unknown as InputsReply;
  expect(['good', 'weak', 'blown'].filter(m => keepsGamma(reply, m, 0.9))).toEqual(['good']);
});
