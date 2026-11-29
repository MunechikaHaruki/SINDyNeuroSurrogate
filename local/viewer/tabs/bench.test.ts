import { expect, test } from 'bun:test';
import { bytes, ratio, times } from './bench.ts';

test('formats sizes and ratios for the table', () => {
  expect(bytes(512)).toBe('512 B');
  expect(bytes(2048)).toBe('2.0 KiB');
  expect(bytes(3 * 1024 * 1024)).toBe('3.0 MiB');
  expect(bytes(null)).toBe('—');
  expect(ratio(1, 4)).toBe(0.25);
  expect(ratio(1, 0)).toBeUndefined();
  expect(times(ratio(2, 1))).toBe('×2.00');
});
