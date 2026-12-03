<!-- report。h+n の PCA と SINDy の代理モデルを、どの区画のどんな軌道で学習したかだけを変えて、同じ細胞の形と電流（Kistler の揺らぐ電流）で比べる。
  実験 limits-by-fit の教師の軸 fits の 3 つ：soma の単一区画、19 区画の中の soma（学習データの基準）、19 区画の中の樹状突起 c07。
  KAM は学習しないので 1 列だけ添える。表は細胞の形 × 学習データの Γ、マスを選ぶとその組の膜電位（原系と置換系）を描く。 -->
<script lang="ts" module>
  import type { Report } from '../lib/app/report.ts';

  export const report: Report = {
    description: '代理モデルの学習データ（どの区画で学習したか）を変えて、細胞の形ごとに比べる',
    experiments: ['limits-by-fit'],
  };
</script>

<script lang="ts">
  import type { InputsReply } from '../../../shared/api/inputs.ts';
  import { lineChart } from '../lib/draw/charts.ts';
  import { plot } from '../lib/draw/plot.ts';
  import Card from '../lib/draw/Card.svelte';
  import { ask } from '../lib/app/api.ts';
  import type { ReportProps } from '../lib/app/report.ts';

  let { views, version, measures }: ReportProps = $props();

  /** 表の列。view は views の位置、model はその実験のモデルの名前、label は見出し。 */
  type Column = { view: number; model: string; label: string };
  const COLUMNS: Column[] = [
    { view: 0, model: 'kam.h+n', label: 'KAM（学習しない）' },
    { view: 0, model: 'pca-sindy-fit-traub1-soma.h+n', label: 'soma の単一区画で学習' },
    { view: 0, model: 'pca-sindy.h+n', label: '19 区画の soma で学習（基準）' },
    { view: 0, model: 'pca-sindy-fit-traub19-c07.h+n', label: '19 区画の c07 で学習' },
  ];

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

  /** 系列の名前から細胞の形の頭を取る。 */
  function shapeOf(input: string): string {
    return input.split('-kistler')[0] ?? input;
  }

  /** 行：学習の系列でない入力（3 つの実験で同じ名前）。 */
  const rows = $derived.by(() => {
    const view = views[0];
    if (!view) return [];
    const trains = new Set(view.models.map(m => m.train).filter((t): t is string => t !== null));
    return view.inputs.filter(i => !trains.has(i));
  });

  /** 列ごとの、その列の学習の系列（学習データの上で評価した行）。KAM は持たない。 */
  function trainOf(column: Column): string | null {
    return views[column.view]?.models.find(m => m.name === column.model)?.train ?? null;
  }

  /** マスの値。キーは `${列の位置}|${入力}`。 */
  type Cell = { gamma: number | null; count: [number, number]; diverged: boolean };
  let cells = $state.raw<Record<string, Cell | string>>({});
  /** 入力ごとの、置き換えた区画と比べた区画（どのマスの答えでも同じなので、最初に届いたものを使う）。 */
  type Where = { targets: string[]; comp: string };
  let wheres = $state.raw<Record<string, Where>>({});
  const whereStore: Record<string, Where> = {};

  /** 読んだマスと、読みに出したマス（画面の状態でない控え）。回り終えた組の値は変わらないので、一度読めば読み直さない。 */
  const store: Record<string, Cell | string> = {};
  const asked: Record<string, boolean> = {};

  /** 控えを画面に写す。 */
  function publish(): void {
    cells = { ...store };
    wheres = { ...whereStore };
  }

  $effect(() => {
    void version;
    COLUMNS.forEach((column, c) => {
      const view = views[column.view];
      if (!view) return;
      const train = trainOf(column);
      const inputs = train ? [...rows, train] : rows;
      for (const input of inputs) {
        const key = `${c}|${input}`;
        if (asked[key]) continue;
        const done = view.pairs.some(p => p.input === input && p.model === column.model && p.state === 'done');
        if (!done) {
          store[key] = '未';
          continue;
        }
        asked[key] = true;
        ask('inputs', { experiment: view.id, input, models: [column.model], waves: false })
          .then(r => {
            const x = r.crossings[column.model]?.[0];
            whereStore[input] = { targets: r.input.replaceTargets, comp: r.comp };
            store[key] = x ? { gamma: x.gamma?.value ?? null, count: x.count, diverged: x.diverged } : '—';
          })
          .catch(e => {
            asked[key] = false;
            store[key] = e instanceof Error ? e.message : String(e);
          })
          .finally(publish);
      }
    });
    publish();
  });

  /** マスの表示。 */
  function shown(cell: Cell | string | undefined): string {
    if (cell === undefined) return '…';
    if (typeof cell === 'string') return cell;
    if (cell.diverged) return '発散';
    return cell.gamma === null ? '—' : cell.gamma.toFixed(2);
  }

  /** 選んだマス（列の位置と入力）と、その膜電位。 */
  let picked = $state<{ column: number; input: string } | null>(null);
  let waves = $state.raw<InputsReply | string>();
  $effect(() => {
    if (!picked) return;
    const column = COLUMNS[picked.column]!;
    const view = views[column.view];
    if (!view) return;
    void version;
    let alive = true;
    waves = undefined;
    ask('inputs', { experiment: view.id, input: picked.input, models: [column.model] })
      .then(r => alive && (waves = r))
      .catch(e => alive && (waves = e instanceof Error ? e.message : String(e)));
    return () => (alive = false);
  });
</script>

<p>区画ごとに分ける必要は見えない。ただし、学習する区画は選ぶ必要がある。</p>

<Card kicker="Γ" title="細胞の形と学習データ" subtitle={`電流は Kistler の揺らぐ電流（σ = 20）。Γ は Δ = ${measures.coincidenceWindow} ms で、soma（単一区画は その区画）の発火を比べる。マスを選ぶと膜電位を描く。`}>
  <table>
    <thead
      ><tr
        ><th>細胞の形</th><th>置き換えた区画</th><th>比べた区画</th>{#each COLUMNS as column, c (c)}<th>{column.label}</th>{/each}</tr
      ></thead
    >
    <tbody>
      {#each rows as input (input)}
        <tr>
          <td>{SHAPES[shapeOf(input)] ?? shapeOf(input)}</td>
          <td class="font-mono">{wheres[input]?.targets.join(' + ') ?? '…'}</td>
          <td class="font-mono">{wheres[input]?.comp ?? '…'}</td>
          {#each COLUMNS.keys() as c (c)}
            <td class="font-mono"><button type="button" class="underline decoration-dotted" onclick={() => (picked = { column: c, input })}>{shown(cells[`${c}|${input}`])}</button></td>
          {/each}
        </tr>
      {/each}
      <tr>
        <td>自分の学習データの上</td>
        <td>—</td>
        <td>—</td>
        {#each COLUMNS as column, c (c)}
          {@const train = trainOf(column)}
          <td class="font-mono"
            >{#if train}<button type="button" class="underline decoration-dotted" onclick={() => (picked = { column: c, input: train })}>{shown(cells[`${c}|${train}`])}</button>{:else}—{/if}</td
          >
        {/each}
      </tr>
    </tbody>
  </table>
  {#snippet info()}<p>3 列の PCA と SINDy の代理モデルは、細胞の形と電流が同じで学習データだけが違う。soma の単一区画は学習電流を soma だけの区画に、19 区画の 2 列は同じ学習電流を 19 区画の soma に入れ、その soma か c07 の軌道で学習する。置き換える区画は、その形の中の Na と DR を持つ区画。「未」はまだ回っていない組。</p>{/snippet}
</Card>

{#if picked}
  {@const column = COLUMNS[picked.column]!}
  <Card kicker="膜電位" title={`${SHAPES[shapeOf(picked.input)] ?? picked.input}、${column.label}`} subtitle="原系（実線）と置換系（破線）。">
    {#if typeof waves === 'string'}
      <p class="note">読めなかった：{waves}</p>
    {:else if !waves}
      <p class="note">読み込み中</p>
    {:else}
      {@const r = waves}
      {#each r.points as point, k (k)}
        <div
          {@attach plot(size =>
            lineChart(size, {
              traces: point.voltages.map(v => ({ label: v.model ?? '元のモデル', points: v.points, dashed: v.model !== null })),
              xDomain: [0, r.input.duration],
              xLabel: '時間 (ms)',
              yLabel: `V（${r.comp}）(mV)`,
            }),
          )}
        ></div>
      {/each}
    {/if}
  </Card>
{/if}
