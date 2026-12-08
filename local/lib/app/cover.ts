// スライドの表紙に入る発表者の情報。公開しないので原稿に書かず、ビューアを置く画面が渡す（viewer.svelte の cover）。渡されなければ表紙に出さない。

/** 発表者。lab は研究室、grade は学年、author は氏名。 */
export type Cover = { lab: string; grade: string; author: string };

let given: Cover | undefined;

/** 発表者を決める。ビューアの入口が、置いた画面から受け取って入れる。 */
export function setCover(cover: Cover | undefined): void {
  given = cover;
}

/** 渡された発表者。 */
export const cover = () => given;
