// 修論の画面（../../reports/thesis.svelte）と、手元で組む処理（../../reports/thesis/build.ts）の間の口。
// ブラウザは typst を走らせられないので、ビューアを置く画面が口を一つ持つ：GET は今ある PDF、POST は組んでから、その PDF を返す。

/** 組んである PDF。url はブラウザが開ける URL、at は組んだ時刻（ミリ秒）。まだ組んでいなければ null。 */
export type Printed = { url: string; at: number } | null;

/** 口の URL。ビューアの入口（viewer.svelte）が、置いた画面から受け取って入れる。無ければ空。 */
let endpoint = '';

/** 口の URL を決める。 */
export function connectThesis(url: string): void {
  endpoint = url;
}

/** 口へ頼む。断られれば、その文（typst の誤りなど）で投げる。 */
async function send(init?: RequestInit): Promise<Printed> {
  if (!endpoint) throw new Error('この画面は修論を組む口を持たない（viewer.svelte の thesis）');
  const response = await fetch(endpoint, init);
  if (!response.ok) {
    const text = await response.text();
    let message = text;
    try {
      message = (JSON.parse(text) as { message: string }).message;
    } catch {
      // JSON でない応答は本文のまま出す
    }
    throw new Error(message);
  }
  return (await response.json()) as Printed;
}

/** 今ある PDF。 */
export const printed = () => send();

/** 組んで、その PDF を返す。 */
export const print = () => send({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
