// 入力のページ（inputs.svelte）の、比べの図の値。回し終えた列ごとに、掃引の点を横に並べた Γ の線（群分け・仕方・減らした状態の数を添える）を作る。
import type { InputsReply } from '../../../shared/api/inputs.ts';

/** 線の 1 点。列 1 本の、掃引の点 1 つでの Γ（決まらないか発散なら null）。x は掃引の値（掃引しなければ点の番号）。 */
export type GammaPoint = {
  model: string;
  group: string;
  method: string;
  reduced: number;
  x: number;
  gamma: number | null;
};

/** 列ごと・掃引の点ごとの Γ。元のモデルが発散した点は null。 */
export function gammaCurves(reply: InputsReply): GammaPoint[] {
  const xs = reply.input.values.length > 0 ? reply.input.values : reply.input.points.map((_, p) => p);
  return reply.columns.flatMap(c =>
    xs.map((x, p) => {
      const row = reply.crossings[c.model]?.[p];
      const lost = reply.points[p]?.lost ?? false;
      return {
        model: c.model,
        group: c.grouping,
        method: c.method,
        reduced: c.reduced,
        x,
        gamma: lost || !row || row.diverged ? null : (row.gamma?.value ?? null),
      };
    }),
  );
}

/** 列が掃引の全部の点で Γ ≥ min を満たすか。元のモデルが発散した点は見ない。列が発散した点は満たさない。どちらも発火しない点（Γ が決まらない）は満たすとみなす。 */
export function keepsGamma(reply: InputsReply, model: string, min: number): boolean {
  return reply.input.points.every((_, p) => {
    if (reply.points[p]?.lost) return true;
    const row = reply.crossings[model]?.[p];
    if (!row || row.diverged) return false;
    return row.gamma === null || row.gamma.value >= min;
  });
}
