// ビューアと、計算する機械の上の API（remote/serve.ts。口の一覧は shared/api.ts、形は画面ごとの shared/api/<口>.ts）の間の口。
// ブラウザは計算する機械へ直に届かないので、ビューアを置く画面が中継を一つ持つ：ビューアは中継の URL（endpoint）へ { op, body } を POST し、
// 中継はサーバーの側で direct を使って API の口 op へ渡す。組み立ては全部 API が済ませて返すので、ここは型を付けて運ぶだけ。
// run は書き換わらないので、run から組む答え（比べ・入力・モデル・学習器・GPU の実測）は覚えておく。
import type { Api } from '../../../../shared/api.ts';

/** API の口 op を 1 つ呼ぶ。届かないか口が断れば、その文で投げる。 */
export type Call = <Op extends keyof Api>(op: Op, body: Api[Op]['body']) => Promise<Api[Op]['reply']>;

/** 指標は大きい run を読むので待つ [ms]。 */
const TIMEOUT = 120_000;

/** API（base は `http://<host>:8787` の形）へ直に届ける（中継の、サーバーの側）。 */
export function direct(base: string): Call {
  return async (op, body) => {
    let response: Response;
    try {
      response = await fetch(`${base}/${op}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(TIMEOUT),
      });
    } catch (e) {
      throw new Error(`計算する機械（${base}）に届かない：${e instanceof Error ? e.message : String(e)}`);
    }
    if (!response.ok) throw new Error(await response.text());
    return await response.json();
  };
}

/** { op, body } を受けて API の口 op へ渡す中継（サーバーの側）。画面の POST の口にそのまま使う。 */
export function relay(base: string): (request: unknown) => Promise<unknown> {
  const send = direct(base);
  return request => {
    const { op, body } = (request ?? {}) as { op: keyof Api; body: never };
    return send(op, body);
  };
}

/** 中継の URL。ビューアの入口（viewer.svelte）が、置いた画面から受け取って入れる。 */
let endpoint = '';

/** 中継の URL を決める。 */
export function connect(url: string): void {
  endpoint = url;
}

/** ビューアから中継へ { op, body } を送る。中継が断れば、その文で投げる。 */
export const call: Call = async (op, body) => {
  if (!endpoint) throw new Error('中継の URL が無い（viewer.svelte の endpoint）');
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ op, body }),
  });
  if (!response.ok) {
    const text = await response.text();
    let message = text;
    try {
      message = (JSON.parse(text) as { message: string }).message;
    } catch {
      // JSON でない応答（開発サーバーやプロキシの HTML）は本文のまま出す
    }
    throw new Error(`研究コードの API（${op}）：${message}`);
  }
  return await response.json();
};

/** 覚えておく口。run は書き換わらないので、run が増えるまでは同じ頼み方に同じ答えが返る。 */
const KEPT = new Set<keyof Api>(['compare', 'inputs', 'model', 'bench']);
/** 覚えた答え。失敗は覚えない。 */
const answered = new Map<string, Promise<unknown>>();

/** 口 op に頼む。覚えておく口なら、同じ頼み方の答えを使い回す。 */
export function ask<Op extends keyof Api>(op: Op, body: Api[Op]['body']): Promise<Api[Op]['reply']> {
  if (!KEPT.has(op)) return call(op, body);
  const key = JSON.stringify([op, body]);
  if (!answered.has(key)) {
    const reply = call(op, body);
    reply.catch(() => answered.delete(key));
    answered.set(key, reply);
  }
  return answered.get(key) as Promise<Api[Op]['reply']>;
}

/** 覚えた答えを忘れる。run が増えた（回し終えた列が増えたかもしれない）ときに呼ぶ。 */
export function forget(): void {
  answered.clear();
}
