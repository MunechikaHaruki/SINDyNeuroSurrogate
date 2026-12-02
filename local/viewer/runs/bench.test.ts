import { expect, test } from 'bun:test';
import type { BenchSummary } from '../../../shared/api/bench.ts';
import { KERNEL, STATE, barsOf } from './bench.ts';

/** test-gpu の 1024 細胞で測った値（元のモデル：書き込み 94208 B、コード 32128 B、定数 360 B）。 */
const ORIGINAL: BenchSummary = {
  cells: 1024,
  storeBytes: 94208,
  spillBytes: 0,
  ncu: null,
  codeBytes: 32128,
  constBytes: 360,
  sections: null,
};

test('a bar splits the VRAM per cell into what each cell writes and the shared kernel spread over the cells', () => {
  expect(barsOf('元のモデル', [ORIGINAL])).toEqual([
    { cells: 1024, model: '元のモデル', part: STATE, bytes: 92 },
    { cells: 1024, model: '元のモデル', part: KERNEL, bytes: 32488 / 1024 },
  ]);
  expect(barsOf('元のモデル', [{ ...ORIGINAL, codeBytes: null }])).toEqual([]);
});
