import { expect, test } from 'bun:test';
import { partsOf, seriesTable } from './series.ts';

const TRAIN = 'fit.traub1-train-in.soma-sub.soma';

test('a series name splits into the net, the current, where it injects and what it replaces, even with negative values', () => {
  expect(partsOf('traub19.c07+soma-kistler.sigma=20-in.soma-sub.c07+soma')).toEqual({
    net: 'traub19.c07+soma',
    current: 'kistler.sigma=20',
    stim: 'soma',
    targets: 'c07+soma',
  });
  expect(partsOf('traub19.soma-release.hold=12.value=-3.33-in.soma-sub.soma')?.current).toBe(
    'release.hold=12.value=-3.33',
  );
  expect(partsOf('nonsense')).toBeNull();
});

test('only the parts that differ between the inputs become columns, and values every input shares are dropped from the current', () => {
  const nets = [
    TRAIN,
    'traub19.soma-kistler.duration=2000.sigma=20-in.soma-sub.soma',
    'traub19.c07-kistler.duration=2000.sigma=20-in.c07-sub.c07',
  ];
  const byNet = seriesTable(nets, new Set([TRAIN]));
  expect(byNet.heads).toEqual(['ネット', '注入', '置き換える区画']);
  expect(byNet.rows[2].cells).toEqual(['traub19.c07', 'c07', 'c07']);
  const currents = [
    'traub19.soma-steady-in.soma-sub.soma',
    'traub19.soma-release.duration=60.hold=12.value=-3.33-in.soma-sub.soma',
    'traub19.soma-quasi.duration=520.period=80-in.soma-sub.soma',
  ];
  const byCurrent = seriesTable(currents, new Set());
  expect(byCurrent.heads).toEqual(['電流']);
  expect(byCurrent.rows.map(r => r.cells[0])).toEqual([
    'steady',
    'release duration=60 hold=12 value=-3.33',
    'quasi duration=520 period=80',
  ]);
  expect(seriesTable(['traub1-steady-in.soma-sub.soma'], new Set()).heads).toEqual(['電流']);
});
