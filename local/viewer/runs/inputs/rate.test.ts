import { expect, test } from 'bun:test';
import { isSteadySweep, meanRate } from './rate.ts';
import type { InputsReply } from '../../../../shared/api/inputs.ts';

test('the mean rate counts the spikes inside the stimulus window only', () => {
  expect(meanRate({ times: [5, 20, 120, 250, 295], features: {} }, [10, 260])).toBe(12);
});

test('only a sweep of the steady current amplitude counts as a steady sweep', () => {
  const input = (current_type: string, param: string | null, values: number[]) => ({ spec: { current_type }, param, values }) as unknown as InputsReply['input'];
  expect(isSteadySweep(input('lin&steady', 'value', [0, 5]))).toBe(true);
  expect(isSteadySweep(input('random&kistler', 'sigma', [10, 15]))).toBe(false);
  expect(isSteadySweep(input('lin&steady', 'value', [5]))).toBe(false);
});
