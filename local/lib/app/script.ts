// スライドの枠（../draw/deck.svelte）と、原稿と声の設定を svx に書き戻す処理（../../reports/slide/script.ts）の間の口。
// ブラウザはファイルを書けないので、ビューアを置く画面が口を一つ持つ：GET ?name=<report> は今のファイルの中身、POST は Change を書いて、書いた後の中身を返す。
import { askHost, posted } from './host.ts';
import type { Voice } from './voice.ts';

/** ファイルの今の中身。scripts はスライドの順の原稿（無ければ空）、voice は声の設定。 */
export type Written = { scripts: string[]; voice?: Voice };
/** 書き換え 1 つ。原稿は at 枚目（0 始まり）を from から to へ（ファイルの側が from でなければ断られる）、または声の設定。 */
export type Change = { name: string } & ({ at: number; from: string; to: string } | { voice: Voice });

/** 口の URL。ビューアの入口（viewer.svelte）が、置いた画面から受け取って入れる。無ければ空で、原稿は読むだけになる。 */
let endpoint = '';

/** 口の URL を決める。 */
export function connectScript(url: string): void {
  endpoint = url;
}

/** 今のファイルの中身。口が無ければ null。 */
export const written = async (name: string) =>
  endpoint ? await askHost<Written>(`${endpoint}?${new URLSearchParams({ name })}`) : null;

/** 書き換えをファイルに書く。last はページを閉じるときの最後の 1 回。 */
export const rewrite = (change: Change, last = false) => askHost<Written>(endpoint, posted(change, last));
