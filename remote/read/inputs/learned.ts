// inputs の口の 1 組のうち、学習した縮約（圧縮器 PCA・AE と右辺 SINDy・UDE）の分：潜在ごとの z と (V, z) の相平面、学習した右辺の傾き、
// 圧縮で元のゲートに戻せるか（列の学習器の decoder で作り直したゲートと誤差）。
import type { Line, Window } from '../../../shared/api/common.ts';
import type { LearnedPair } from '../../../shared/api/inputs.ts';
import { RUN, type WaveMeta, compArray, variablesOf } from '../../../shared/runs.ts';
import { type Context, learnersOf } from '../lib/context.ts';
import { errorOf, rebuiltOf, reconstructor } from '../lib/comparison.ts';
import { type Span, WAVE, arrayLine, line, slopeCompare, trajectory, wavesOf, zoomOf } from '../lib/waves.ts';

/** この入力の上での圧縮：列の学習器ごとに、群のゲートの元の時系列と、射影した z（projected/）から作り直した時系列（範囲 zoom）と、掃引の点の全区間のゲートごとの再構成誤差。
 * ゲートは元のモデルの run の値。 */
export function rebuiltAt(
  ctx: Context,
  at: {
    run: string;
    original: string;
    meta: WaveMeta;
    projected: WaveMeta;
    root: string;
    id: number;
    comp: string;
  },
  span: Span,
  requested: Window | undefined,
): Pick<LearnedPair, 'rebuilt' | 'zoom' | 'order' | 'errors'> {
  const { run, original, meta, projected, root, id, comp } = at;
  const zoom = zoomOf(ctx.files.column(compArray(original, RUN.waves, meta, WAVE, id, 'V')), span, requested);
  const close = { ...span, start: zoom[0], end: zoom[1] };
  const rebuilt: LearnedPair['rebuilt'] = [];
  const errors: LearnedPair['errors'] = [];
  const learners = learnersOf(ctx, run);
  for (const { decode, own } of learners) {
    const latents = decode.axes.map(axis => ctx.files.column(compArray(run, root, projected, WAVE, id, axis.latent)));
    const refs = decode.gates.map(gate => compArray(original, RUN.waves, meta, WAVE, id, gate));
    const gates = refs.map(ref => ctx.files.column(ref));
    const built = rebuiltOf(reconstructor(decode, own), latents, decode.gates.length);
    decode.gates.forEach((gate, g) => {
      rebuilt.push({
        gate,
        comp,
        original: line(ctx.files, refs[g], close),
        rebuilt: built ? arrayLine(built[g], close) : [],
      });
      errors.push({ gate, ...errorOf(gates[g], built?.[g] ?? null) });
    });
  }
  return { rebuilt, zoom, order: learners[0]?.decode.order ?? [], errors };
}

/** 1 組（学習した縮約。掃引の点 1 つの、元のモデル original と列 run）の、区画 comp の潜在空間。潜在ごとに z の時系列と (V, z) の相平面。
 * projected でなければ（区画を置き換えていない）潜在は無く、replaced でなければ（発散した点）置換系を描かない。 */
export function learnedPairOf(
  ctx: Context,
  at: {
    model: string;
    run: string;
    comp: string;
    id: number;
    projected: boolean;
    replaced: boolean;
    original: string;
    meta: WaveMeta;
  },
  span: Span,
  zoom: Window | undefined,
): LearnedPair {
  const { run, id, replaced } = at;
  const root = RUN.projected(at.comp);
  const projected = at.projected ? ctx.files.json<WaveMeta>(run, RUN.meta(root)) : undefined;
  const names = projected ? variablesOf(projected, id).filter(name => name !== 'V') : [];
  const own = wavesOf(ctx, run);
  const ownNames = variablesOf(own, id);
  // 時系列（z・ゲート・dz/dt）は同じ範囲で返す。(V, z) 平面は全区間
  const window = zoomOf(ctx.files.column(compArray(at.original, RUN.waves, at.meta, WAVE, id, 'V')), span, zoom);
  const close = { ...span, start: window[0], end: window[1] };
  const latents: Record<string, Line[]> = {};
  for (const name of names) {
    latents[name] = [
      { label: '原系', points: line(ctx.files, compArray(run, root, projected!, WAVE, id, name), close) },
    ];
    if (replaced && ownNames.includes(name))
      latents[name].push({
        label: '置換系',
        points: line(ctx.files, compArray(run, RUN.waves, own, WAVE, id, name), close),
      });
  }
  const phases: Record<string, Line[]> = {};
  if (projected) {
    const v = compArray(run, root, projected, WAVE, id, 'V');
    for (const name of names) {
      phases[name] = [
        {
          label: '原系（射影）',
          points: trajectory(ctx.files, v, compArray(run, root, projected, WAVE, id, name), span),
        },
      ];
      if (replaced && ownNames.includes('V') && ownNames.includes(name))
        phases[name].push({
          label: '置換系',
          points: trajectory(
            ctx.files,
            compArray(run, RUN.waves, own, WAVE, id, 'V'),
            compArray(run, RUN.waves, own, WAVE, id, name),
            span,
          ),
        });
    }
  }
  const slopes =
    projected && ctx.files.text(run, RUN.meta(RUN.slope(at.comp))) !== null
      ? slopeCompare(
          ctx.files,
          names.map(name => ({
            label: name,
            slope: compArray(run, RUN.slope(at.comp), projected, WAVE, id, name),
            rhs: compArray(run, RUN.predicted(at.comp), projected, WAVE, id, name),
          })),
          close,
        )
      : null;
  const heldOut = projected
    ? rebuiltAt(ctx, { run, original: at.original, meta: at.meta, projected, root, id, comp: at.comp }, span, window)
    : { rebuilt: [], zoom: window, order: [], errors: [] };
  return {
    family: 'learned',
    model: at.model,
    latents,
    phases,
    slopes,
    ...heldOut,
  };
}
