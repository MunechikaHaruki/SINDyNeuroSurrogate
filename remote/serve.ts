// 計算する機械の側の通信。runs の隣に立つ API（Bun.serve、POST /<口>、既定のポート 8787）。口の形は shared/api.ts で、ここは口を回す側（run/）と答えを作る側（read/）の関数に渡すだけ。
// 口は見せる画面ごとに 1 つ：左の目次と実験の見出し（experiments・experiment）、全部のタブの上の比べ（compare）、タブの inputs、model、bench。
// 発表の中継（talk。./talk/）だけは runs を読まず、GET /talk で iPad の発表者の画面（./talk/pad.html）も返す。run の保存の形を知るのはこちらだけで、
// 波形は回線に出さず、間引いた線・軌跡・分布・指標にしてから返す。宣言は読まない。知っているのは resolved/（spec と宣言の写し plans.json）と runs だけ。何も回さない（回すのは local/cli.ts run）。
// runs の置き場は SINDY_RUNS（イメージでは /runs）。
//   bun remote/serve.ts
import { join } from 'node:path';
import type { Api } from '../shared/api.ts';
import { bench } from './read/bench.ts';
import { compare } from './read/compare.ts';
import { seriesComparison } from './read/lib/comparison.ts';
import type { Context } from './read/lib/context.ts';
import { experiment, experiments } from './read/experiments.ts';
import { inputs } from './read/inputs.ts';
import { model } from './read/model.ts';
import { runFiles } from './read/lib/waves.ts';
import { RUNS } from './run/places.ts';
import { relay } from './talk/talk.ts';

const PORT = Number(process.env.SINDY_PORT ?? 8787);
/** iPad の発表者の画面。 */
const PAD = join(import.meta.dir, 'talk/pad.html');

type Handlers = { [Op in keyof Api]: (body: Api[Op]['body']) => Api[Op]['reply'] };

/** runs の置き場 1 つの口。読んだ .f64・特徴量・指標はこの中で覚える。 */
export function handlers(runs: string): Handlers {
  const files = runFiles(runs);
  const ctx: Context = { runs, files, metrics: seriesComparison(files) };
  return {
    experiments: () => experiments(runs),
    experiment: body => experiment(runs, body.experiment),
    compare: body => compare(ctx, body),
    inputs: body => inputs(ctx, body),
    model: body => model(ctx, body),
    bench: body => bench(ctx, body),
    talk: relay(),
  };
}

/** POST /<口> の JSON を口に渡す応答。口が投げた誤りは 400 で文を返す。 */
export function server(runs: string): (request: Request) => Promise<Response> {
  const ops = handlers(runs);
  return async request => {
    const op = new URL(request.url).pathname.slice(1);
    if (request.method === 'GET' && (op === 'talk' || op === 'talk/'))
      return new Response(Bun.file(PAD), { headers: { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' } });
    if (request.method !== 'POST') return new Response('POST だけ受ける', { status: 405 });
    if (!Object.hasOwn(ops, op)) return new Response(`知らない口 ${op}`, { status: 404 });
    // JSON だけ受ける。ブラウザで開いた他のサイトが text/plain の POST で仕事を起こせないよう、preflight の要る形に限る
    if (!request.headers.get('content-type')?.startsWith('application/json'))
      return new Response('JSON だけ受ける', { status: 415 });
    try {
      const body = await request.json();
      return Response.json((ops[op as keyof Api] as (body: unknown) => unknown)(body));
    } catch (e) {
      return new Response(e instanceof Error ? e.message : String(e), { status: 400 });
    }
  };
}

if (import.meta.main) {
  Bun.serve({ port: PORT, hostname: '0.0.0.0', fetch: server(RUNS) });
  console.log(`runs ${RUNS} を :${PORT} で返す`);
}
