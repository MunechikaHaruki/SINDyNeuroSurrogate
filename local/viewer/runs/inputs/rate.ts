// 定常電流の掃引の系列の i-f カーブ（rate.svelte）の計算。掃引の点ごとに、刺激の窓の中の発火の数を窓の長さで割った平均の発火率を出す。
import type { InputsReply, SpikeTrain } from '../../../../shared/api/inputs.ts';

/** 系列が定常電流の大きさの掃引か。電流の種類（lin&steady のように & でつなぐ）に steady を含み、掃引する変数が value で、点が 2 つ以上。 */
export function isSteadySweep(input: InputsReply['input']): boolean {
  return input.spec.current_type.split('&').includes('steady') && input.param === 'value' && input.values.length > 1;
}

/** 刺激の窓 [start, end] ms の中の発火の数を、窓の長さで割った発火率 [Hz]。 */
export function meanRate(train: SpikeTrain, [start, end]: [number, number]): number {
  let count = 0;
  for (const t of train.times) if (t >= start && t <= end) count++;
  return count / ((end - start) / 1000);
}

/** 線ごとの i-f カーブ。元のモデルと、答えに入っている列。点は (電流, 発火率)。元のモデルが発散した点（lost）と、列が発散した点は落とす。 */
export function rateCurves(r: InputsReply): { label: string; points: { x: number; y: number }[] }[] {
  const window = r.input.stimulus;
  const curves = [];
  const original = [];
  for (let k = 0; k < r.input.values.length; k++) {
    const train = r.spikes.original[k];
    if (train && !r.points[k]?.lost) original.push({ x: r.input.values[k], y: meanRate(train, window) });
  }
  curves.push({ label: '元のモデル', points: original });
  for (const c of r.columns) {
    const points = [];
    for (let k = 0; k < r.input.values.length; k++) {
      const train = r.spikes.columns[c.model]?.[k];
      if (train && !r.points[k]?.diverged.includes(c.model)) points.push({ x: r.input.values[k], y: meanRate(train, window) });
    }
    curves.push({ label: c.model, points });
  }
  return curves;
}
