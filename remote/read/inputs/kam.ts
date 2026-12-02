// inputs の口の 1 組のうち、KAM の分：元のゲートの等価電位と置換系の ψ（Kepler 1992 の図 2 の形の時系列と、図 4 の形の (V, 電位) の軌道）。
import type { Window } from '../../../shared/api/common.ts';
import type { KamPair } from '../../../shared/api/inputs.ts';
import { RUN, type WaveMeta, compArray, variablesOf } from '../../../shared/runs.ts';
import { type Context, learnersOf } from '../lib/context.ts';
import { equivalentOf } from '../lib/comparison.ts';
import { PATH_POINTS, type Span, WAVE, arrayLine, compact, line, path, trajectory, wavesOf, zoomOf } from '../lib/waves.ts';

/** 1 組（KAM。掃引の点 1 つの、元のモデル original と列 run）の、区画 comp の等価電位（Kepler 1992 の図 2 の形の時系列と、図 4 の形の (V, 電位) の軌道）。
 * 群のゲートの元の値を、列の学習器の decoder の曲線 x̄_i(ψ) を逆に読んで等価電位にし、置換系を回した ψ と同じ mV の軸に並べる。
 * projected でなければ（区画を置き換えていない）群は無く、replaced でなければ（発散した点）置換系の ψ を描かない。 */
export function kamPairOf(
  ctx: Context,
  at: { model: string; run: string; id: number; projected: boolean; replaced: boolean; original: string; meta: WaveMeta },
  span: Span,
  zoom: Window | undefined,
): KamPair {
  const { run, id, original, meta } = at;
  const voltage = ctx.files.column(compArray(original, RUN.waves, meta, WAVE, id, 'V'));
  const window = zoomOf(voltage, span, zoom);
  const close = { ...span, start: window[0], end: window[1] };
  const learners = at.projected ? learnersOf(ctx, run) : [];
  const own = wavesOf(ctx, run);
  const ownNames = variablesOf(own, id);
  const present = variablesOf(meta, id);
  const groups: KamPair['groups'] = [];
  for (const learner of learners) {
    if (learner.own.kind !== 'kam') continue;
    const axis = learner.decode.axes[0];
    const gates: KamPair['groups'][number]['gates'] = [];
    learner.decode.gates.forEach((gate, g) => {
      // 元のモデルの run が持つゲートだけ（区画の型の状態なので、実際の run ではどれも持つ）
      if (!present.includes(gate)) return;
      const values = ctx.files.column(compArray(original, RUN.waves, meta, WAVE, id, gate));
      const potential = equivalentOf(axis.z, axis.gates[g], values);
      gates.push({
        gate,
        potential: arrayLine(potential, close),
        phase: compact(path(voltage, potential, span.t0, span.dt, span.start, span.end, PATH_POINTS)),
      });
    });
    const replaced = at.replaced && ownNames.includes(axis.latent) && ownNames.includes('V');
    const psi = replaced ? line(ctx.files, compArray(run, RUN.waves, own, WAVE, id, axis.latent), close) : null;
    const psiPhase = replaced
      ? trajectory(
          ctx.files,
          compArray(run, RUN.waves, own, WAVE, id, 'V'),
          compArray(run, RUN.waves, own, WAVE, id, axis.latent),
          span,
        )
      : null;
    groups.push({ latent: axis.latent, criterion: learner.own.criterion, gates, psi, psiPhase });
  }
  return {
    family: 'kam',
    model: at.model,
    zoom: window,
    order: learners[0]?.decode.order ?? [],
    voltage: arrayLine(voltage, close),
    groups,
  };
}
