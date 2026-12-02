// report の約束。Svelte の report（../../reports/<名前>.svelte）は module で report（道案内の一文と、読む実験の id）を出し、
// ビューアはその実験を計算する機械から読んで、書いた順に views として渡す。svx の report（../../reports/[<まとまり>/]<名前>.svx）は人が書く文章で、置く図と計算は隣の <名前>/ の部品を import する。
import type { ExperimentView, Experiments } from '../../../../shared/api/experiments.ts';

/** Svelte の report の宣言。description は左の目次に出す一文、experiments は読む実験の id。 */
export type Report = { description: string; experiments: string[] };

/** Svelte の report が受け取るもの。views は report.experiments の順の実験、version は run の数（増えたら読み直す）、measures は比べ方の物差し。 */
export type ReportProps = { views: ExperimentView[]; version: number; measures: Experiments['measures'] };

/** svx の report の frontmatter。description は左の目次に出す一文、ほかは原典の書誌。 */
/** svx の report の frontmatter。slides が true ならスライド（本文の --- で区切る。../draw/deck.svelte）。 */
export type SvxMeta = { description: string; title?: string; sources?: string[]; venue?: string; author?: string; affiliation?: string; slides?: boolean };
