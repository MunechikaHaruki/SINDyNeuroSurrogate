import { expect, test } from 'bun:test';
import { kamCurrent, kistlerCurrent, kistlerKnots, respond } from './model.ts';

const KISTLER = { mean: 0, sigma: 20, interval: 2, seed: 0 };
const KAM = { mean: 5, amplitude: 10, period: 80 };

test('the Kistler current passes through its knots and is linear between them', () => {
  const knots = kistlerKnots(KISTLER, 4);
  const current = kistlerCurrent(KISTLER, 4);
  expect(current(0)).toBeCloseTo(knots[0], 12);
  expect(current(2)).toBeCloseTo(knots[1], 12);
  expect(current(1)).toBeCloseTo((knots[0] + knots[1]) / 2, 12);
  expect(knots[0]).toBeCloseTo(15.7437, 3);
});

test('the quasi-periodic current is I0 at t = 0', () => {
  expect(kamCurrent(KAM)(0)).toBe(5);
});

test('Traub fires the representative number of spikes for each current over 500 ms', () => {
  const kistler = respond(kistlerCurrent(KISTLER, 500), 500);
  const kam = respond(kamCurrent(KAM), 500);
  expect(kistler.spikes.length).toBe(10);
  expect(kistler.spikes[0]).toBeCloseTo(71.95, 1);
  expect(kam.spikes.length).toBe(17);
  expect(kam.spikes[0]).toBeCloseTo(7.25, 1);
});
