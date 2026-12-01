import { describe, expect, test } from 'bun:test';
import {
  V_DOMAIN,
  alpha,
  deviationH,
  deviationN,
  equivalentPotential,
  equivalentVelocity,
  rate,
  recovery,
  steady,
  steadyPoints,
  weightN,
  weightedDeviation,
  type Gate,
} from './model.ts';

const GATES: Gate[] = ['m', 'h', 'n'];

describe('HH gates', () => {
  test('pins the steady values and rates at rest (−65 mV)', () => {
    expect(steady('m', -65)).toBeCloseTo(0.05293, 4);
    expect(steady('h', -65)).toBeCloseTo(0.59612, 4);
    expect(steady('n', -65)).toBeCloseTo(0.31768, 4);
    expect(rate('m', -65)).toBeCloseTo(4.22356, 4);
    expect(rate('h', -65)).toBeCloseTo(0.11743, 4);
    expect(rate('n', -65)).toBeCloseTo(0.1832, 4);
  });

  test('takes the limit 1 of ξ/(1 − e^{−ξ}) at the removable points', () => {
    expect(alpha('m', -40)).toBeCloseTo(1, 10);
    expect(alpha('n', -55)).toBeCloseTo(0.1, 10);
  });

  test('samples the steady curve every 0.5 mV over the domain', () => {
    const points = steadyPoints('h', V_DOMAIN);
    expect(points.length).toBe(401);
    expect(points[0].x).toBe(-120);
    expect(points[400].x).toBe(80);
  });
});

describe('equivalent potentials (§2, eq. 1)', () => {
  test('inverting the steady curve returns the original voltage for every gate', () => {
    for (const gate of GATES) {
      for (const v of [-80, -60, -40, -20]) {
        expect(equivalentPotential(gate, steady(gate, v))).toBeCloseTo(v, 6);
      }
    }
  });

  test('pins the book default (h, x = 0.3, V = −40 mV)', () => {
    const v = equivalentPotential('h', 0.3);
    expect(v).toBeCloseTo(-56.3335, 3);
    expect(equivalentVelocity('h', -40, v)).toBeCloseTo(3.3892, 3);
  });

  test('the nullcline of eq. (1) is v = V', () => {
    for (const gate of GATES) {
      expect(equivalentVelocity(gate, -50, -50)).toBeCloseTo(0, 10);
    }
  });
});

describe('weighted mean and deviations (§3, eqs. 2–3)', () => {
  test('pins the book default (v_h = −50, v_n = −30, α_h = 0.4)', () => {
    const lever = { potentialH: -50, potentialN: -30, weightH: 0.4 };
    expect(weightN(lever)).toBeCloseTo(0.6, 12);
    expect(recovery(lever)).toBeCloseTo(-38, 10);
    expect(deviationH(lever)).toBeCloseTo(-12, 10);
    expect(deviationN(lever)).toBeCloseTo(8, 10);
  });

  test('weights sum to 1 and the consistency condition Σ α δ = 0 holds', () => {
    for (const weightH of [0, 0.25, 0.4, 0.75, 1]) {
      const lever = { potentialH: -70, potentialN: -20, weightH };
      expect(weightH + weightN(lever)).toBeCloseTo(1, 12);
      expect(weightedDeviation(lever)).toBeCloseTo(0, 10);
    }
  });
});
