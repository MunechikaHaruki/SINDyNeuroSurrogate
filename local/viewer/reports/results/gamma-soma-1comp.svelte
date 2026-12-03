<!-- まとまり results の Svelte のページ。学習データを soma の単一区画で取っていたときの Γ を、計算する機械に頼まずに手元の控え（gamma-soma-1comp/gammas.json）から表にする。
  実験 all-groupings-1comp（群分け × 仕方）、hn-limits-by-current（入力の電流）、hn-limits-by-net（細胞の形）の、入力 × モデル × 掃引の点ごとの Γ と発火の数。学習データを変えた後の結果は各実験のページで見る。 -->
<script lang="ts" module>
  import type { Page } from '../../lib/app/report.ts';

  export const page: Page = {
    description: 'soma の単一区画で学習していたときの Γ の控え（群分け、電流、細胞の形）',
  };
</script>

<script lang="ts">
  import Card from '../../lib/draw/Card.svelte';
  import snapshot from './gamma-soma-1comp/gammas.json';

  /** 控えの 1 行。入力 × モデル × 掃引の点。count は発火の数（元、モデル）。 */
  type Row = {
    experiment: string;
    input: string;
    training: boolean;
    comp: string;
    point: string;
    model: string;
    gamma: number | null;
    count: number[];
    diverged: boolean;
  };
  const rows = snapshot.rows as Row[];

  /** 実験の行だけ。 */
  function of(experiment: string): Row[] {
    return rows.filter(r => r.experiment === experiment);
  }

  /** マスの文字。発散、決まらない（どちらも発火しない）、Γ。 */
  function cell(row: Row | undefined): string {
    if (!row) return '';
    if (row.diverged) return '発散';
    return row.gamma === null ? '—' : row.gamma.toFixed(2);
  }

  /** マスの下に添える発火の数（元 → モデル）。 */
  function counts(row: Row | undefined): string {
    return row ? `${row.count[0]} → ${row.count[1]}` : '';
  }

  /** モデルの名前（<仕方>.<群分け>）を仕方と群分けに分ける。 */
  function split(model: string): { method: string; grouping: string } {
    const at = model.lastIndexOf('.');
    return { method: model.slice(0, at), grouping: model.slice(at + 1) };
  }

  // 群分け × 仕方（all-groupings-1comp）
  const METHODS = ['kam', 'kam-absorb-m', 'pca-sindy', 'ae-sindy'];
  const groupingRows = of('all-groupings-1comp');
  const groupings = [...new Set(groupingRows.map(r => split(r.model).grouping))];
  function groupingCell(grouping: string, method: string, training: boolean): Row | undefined {
    return groupingRows.find(r => r.training === training && r.model === `${method}.${grouping}`);
  }

  /** 入力の名前から、電流の見出し。 */
  function currentOf(input: string): string {
    if (input.startsWith('fit.')) return '学習データ';
    if (input.includes('-steady')) return '定常電流';
    if (input.includes('-kistler')) return 'Kistler の揺らぐ電流';
    if (input.includes('-release')) return 'Kepler 図 3（過分極を外す）';
    if (input.includes('-switch')) return 'Kepler 図 5（過分極から脱分極へ）';
    if (input.includes('-quasi')) return 'Kepler 図 8（準周期）';
    if (input.includes('-train')) return '学習と同じ種類（乱数違い）';
    return input;
  }

  /** 細胞の形の見出し。系列の名前の頭（電流の前）→ 人が読む名前。 */
  const SHAPES: Record<string, string> = {
    'traub19.soma': 'soma だけ',
    'traub19.c07': 'c07 だけ',
    'traub19.c09': 'c09 だけ',
    'traub19.c07+soma': 'c07 + soma',
    'traub19.soma+c09': 'soma + c09',
    'traub19.c05+c06+c07+soma+c09+c10+c11': '7 区画（c05〜c11）',
    traub19: '19 区画',
  };
  function shapeOf(input: string): string {
    if (input.startsWith('fit.')) return '学習データ（単一区画）';
    const head = input.split('-kistler')[0] ?? input;
    return SHAPES[head] ?? head;
  }

  /** 2 列（KAM と PCA + SINDy）の表の行：入力と点ごと。 */
  function pairRows(experiment: string): { input: string; point: string; kam?: Row; pca?: Row }[] {
    const list: { input: string; point: string; kam?: Row; pca?: Row }[] = [];
    for (const r of of(experiment)) {
      let row = list.find(x => x.input === r.input && x.point === r.point);
      if (!row) {
        row = { input: r.input, point: r.point };
        list.push(row);
      }
      if (r.model.startsWith('kam')) row.kam = r;
      else row.pca = r;
    }
    return list;
  }
  const currentRows = pairRows('hn-limits-by-current');
  const netRows = pairRows('hn-limits-by-net');
</script>

<p class="note">{snapshot.description} Γ は Δ = {snapshot.window_ms} ms。マスの下は発火の数（元 → モデル）。「—」はどちらも発火しない点。</p>

<Card kicker="all-groupings-1comp" title="群分けと仕方" subtitle="単一区画の soma。Kistler の揺らぐ電流（σ = 20、2000 ms）と、学習データの上。">
  {#each [false, true] as training (training)}
    <h3>{training ? '学習データの上' : 'Kistler の揺らぐ電流'}</h3>
    <table>
      <thead
        ><tr
          ><th>群分け</th>{#each METHODS as method (method)}<th>{method}</th>{/each}</tr
        ></thead
      >
      <tbody>
        {#each groupings as grouping (grouping)}
          <tr>
            <td class="font-mono">{grouping}</td>
            {#each METHODS as method (method)}
              {@const row = groupingCell(grouping, method, training)}
              <td class="font-mono">{cell(row)}<br /><small>{counts(row)}</small></td>
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  {/each}
</Card>

<Card kicker="hn-limits-by-current" title="入力の電流" subtitle="19 区画から soma だけを抜き出した単一区画で、h+n を置き換える。">
  <table>
    <thead><tr><th>電流</th><th>点</th><th>KAM</th><th>PCA + SINDy</th></tr></thead>
    <tbody>
      {#each currentRows as row (`${row.input}|${row.point}`)}
        <tr>
          <td>{currentOf(row.input)}</td>
          <td>{row.point}</td>
          <td class="font-mono">{cell(row.kam)}<br /><small>{counts(row.kam)}</small></td>
          <td class="font-mono">{cell(row.pca)}<br /><small>{counts(row.pca)}</small></td>
        </tr>
      {/each}
    </tbody>
  </table>
</Card>

<Card kicker="hn-limits-by-net" title="細胞の形" subtitle="Kistler の揺らぐ電流（σ = 20）。h+n が効く区画を全部置き換え、soma（単一区画はその区画）の発火を比べる。">
  <table>
    <thead><tr><th>細胞の形</th><th>KAM</th><th>PCA + SINDy</th></tr></thead>
    <tbody>
      {#each netRows as row (`${row.input}|${row.point}`)}
        <tr>
          <td>{shapeOf(row.input)}</td>
          <td class="font-mono">{cell(row.kam)}<br /><small>{counts(row.kam)}</small></td>
          <td class="font-mono">{cell(row.pca)}<br /><small>{counts(row.pca)}</small></td>
        </tr>
      {/each}
    </tbody>
  </table>
</Card>
