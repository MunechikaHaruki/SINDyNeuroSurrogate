import { describe, expect, test } from 'bun:test';
import { cellColor, cellText, matrixTable } from './matrix.ts';
import { PALETTE } from './palette.ts';

describe('matrixTable', () => {
  test('colors a cell by its sign and log size, and leaves 0 blank', () => {
    expect(cellColor(0, 10)).toBe('transparent');
    expect(cellColor(10, 10)).toBe(`color-mix(in srgb, ${PALETTE.green} 70%, white)`);
    expect(cellColor(-10, 10)).toBe(`color-mix(in srgb, ${PALETTE.rust} 70%, white)`);
  });

  test('writes 0 as a dot and switches to exponents outside 0.01 to 1000', () => {
    expect([cellText(0), cellText(1.23456), cellText(1234), cellText(0.001)]).toEqual([
      '·',
      '1.23',
      '1.2e+3',
      '1.0e-3',
    ]);
  });

  test('puts the headers and one cell per value in the table', () => {
    const html = matrixTable({ rows: ['a', 'b'], columns: ['x'], values: [[1], [0]] });
    expect(html.match(/<td /g)?.length).toBe(2);
    expect(html).toContain('>a</th>');
    expect(html).toContain('>·</td>');
  });
});
