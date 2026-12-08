// report の約束。svx の report（../../reports/[<まとまり>/]<名前>.svx）は人が書く文章で、置く図と計算は隣の <名前>/ の部品を import する。
// Svelte のページ（../../reports/[<まとまり>/]<名前>.svelte）は、人が書く文章を svx で持たないもの（その場で計算する図、修論の PDF）で、module で page（道案内の一文）を出し、計算と原稿は隣の <名前>/ に置く。

import type { Voice } from './voice.ts';

/** Svelte のページの宣言。description は左の目次に出す一文。 */
export type Page = { description: string };

/** svx の report の frontmatter。description は左の目次に出す一文、ほかは原典の書誌。slides が true ならスライド（本文の --- で区切る。../draw/deck.svelte）で、voice はその原稿を読み上げる声（./voice.ts）。 */
export type SvxMeta = { description: string; title?: string; sources?: string[]; venue?: string; author?: string; affiliation?: string; slides?: boolean; voice?: Voice };
