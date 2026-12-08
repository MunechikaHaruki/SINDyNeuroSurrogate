<!-- GPU の実測の部品。実験の GPU の実測を系列とモデルのボタンで 1 本ずつ切り替えて（inputs の入力の選び方と同じ）、run に置いたツールの出力の目録（細胞の数/ファイル）を並べ、押したファイルの中身を API から読んで新しいタブで開く。
  その下に、並列数ごとの 1 細胞あたりの VRAM の図と、1 ステップの VRAM への書き込みの表（ncu.csv と cuobjdump.txt の元の列は、開いたときだけ読む）。実験のページが bench のタブに置く。 -->
<script lang="ts">
  import type { BenchReply } from '../../../shared/api/bench.ts';
  import { ask } from '../../lib/app/api.ts';
  import Card from '../../lib/draw/Card.svelte';
  import * as Plot from '@observablehq/plot';
  import { axis, plot, PLOT_BASE, type Size } from '../../lib/draw/plot.ts';
  import { SERIES } from '../../lib/draw/palette.ts';

  let { experiment, version }: { experiment: string; version: number } = $props();
  let reply = $state<BenchReply | null>(null);
  let error = $state('');
  /** 測った系列（宣言の順）。 */
  const series = $derived([...new Set(reply?.benches.map(b => b.input) ?? [])]);
  /** 見る系列とモデル。選ぶ前は最初のもの。 */
  let chosenSeries = $state('');
  let chosenModel = $state<string | null>(null);
  const input = $derived(series.includes(chosenSeries) ? chosenSeries : series[0]);
  const models = $derived(reply?.benches.filter(b => b.input === input) ?? []);
  const shown = $derived(models.find(b => b.model === chosenModel) ?? models[0]);

  /** ncu.csv と cuobjdump.txt の元の列も読むか。1 ステップの書き込みの表の「元の列」を開いたときだけ。 */
  let detail = $state(false);
  $effect(() => {
    const body = { experiment, detail };
    void version;
    let stale = false;
    // 読み直しの間も前の答えを出しておく（空にするとカードが作り直され、開いた説明が閉じる）
    error = '';
    ask('bench', body)
      .then(result => {
        if (!stale) reply = result;
      })
      .catch(e => {
        if (!stale) error = `GPU の実測を読めない：${e instanceof Error ? e.message : String(e)}`;
      });
    return () => {
      stale = true;
    };
  });

  /** ファイル 1 つの中身を API から読み、新しいタブで開く（JSON と CSV もブラウザがそのまま見せる文字にする）。タブは押したその場で開けておく（待ってから開くとブラウザが止める）。 */
  async function open(bench: string, path: string): Promise<void> {
    const tab = window.open('', '_blank');
    try {
      const result = await ask('bench', { experiment, open: { bench, path } });
      const text = result.opened?.text ?? `${path} が無い`;
      const url = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
      if (tab) tab.location.href = url;
    } catch (e) {
      tab?.close();
      error = `ファイルを読めない：${e instanceof Error ? e.message : String(e)}`;
    }
  }

  /** 実測 1 本のファイルの目録を、ファイルの名前 × 細胞の数の表にする（パスは `<細胞の数>/<ファイルの名前>`）。 */
  function gridOf(files: { path: string; bytes: number }[]): { cells: string[]; names: string[]; sizes: Record<string, number> } {
    const cells: string[] = [];
    const names: string[] = [];
    const sizes: Record<string, number> = {};
    for (const file of files) {
      const [count, name] = file.path.split('/');
      if (!cells.includes(count)) cells.push(count);
      if (!names.includes(name)) names.push(name);
      sizes[file.path] = file.bytes;
    }
    return { cells, names, sizes };
  }

  /** 1 細胞あたりの VRAM の内訳の名前。 */
  const STATE = '持ち越す状態';
  const KERNEL = 'カーネルのコードと定数';
  /** 1 細胞あたりの VRAM の棒の段。モデルごと、測った細胞の数ごと（値は API が割ったもの）。 */
  const bars = $derived.by(() => {
    const all: { cells: number; model: string; part: string; bytes: number }[] = [];
    for (const b of models)
      for (const row of b.summary) {
        if (!row.perCell) continue;
        const model = b.model ?? '元のモデル';
        all.push({ cells: row.cells, model, part: STATE, bytes: row.perCell.state });
        all.push({ cells: row.cells, model, part: KERNEL, bytes: row.perCell.kernel });
      }
    return all;
  });

  /** 測った細胞の数ごとに横へ並べ、その中にモデルの棒を立て、持ち越す状態とカーネルを積む。 */
  function costChart({ width, height }: Size): Element {
    const order = models.map(b => b.model ?? '元のモデル');
    return Plot.plot({
      ...PLOT_BASE,
      width: Math.max(280, width),
      height,
      marginTop: 50,
      marginBottom: 50,
      fx: { axis: 'bottom', ...axis('並列数（細胞）'), tickFormat: (n: number) => n.toLocaleString() },
      x: { axis: 'top', domain: order, label: null },
      y: { ...axis('1 細胞あたりの VRAM (B)'), grid: true },
      color: { domain: [STATE, KERNEL], range: [SERIES[0], SERIES[1]], legend: true },
      marks: [Plot.barY(bars, { fx: 'cells', x: 'model', y: 'bytes', fill: 'part', order: [STATE, KERNEL], tip: true }), Plot.ruleY([0])],
    });
  }

  /** バイト数を B・KiB・MiB の文字にする。 */
  function bytes(value: number | null): string {
    if (value === null) return '—';
    if (value >= 1024 * 1024) return `${(value / 1024 / 1024).toFixed(1)} MiB`;
    if (value >= 1024) return `${(value / 1024).toFixed(1)} KiB`;
    return `${value.toFixed(0)} B`;
  }

  /** 中身の大きさの文字。 */
  function size(bytes: number): string {
    return bytes >= 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${bytes} B`;
  }
</script>

<Card kicker="生データ" title="GPU の実測" subtitle="実測ごとの、ツールの出力そのもの。リンクで開く。">
  {#if error}
    <p class="note" aria-live="polite">停止：{error}</p>
  {:else if !reply}
    <p class="note">読んでいる。</p>
  {:else if reply.benches.length === 0}
    <p class="note">この実験は GPU の実測を持たない。</p>
  {:else}
    <div class="not-prose flex flex-wrap items-center gap-2">
      <span class="text-sm text-muted-foreground">系列</span>
      {#each series as name (name)}
        <button type="button" class={['rounded-md border px-3 py-1 font-mono text-sm', name === input ? 'border-green bg-green/10 text-green' : 'border-line hover:bg-line/40']} onclick={() => (chosenSeries = name)}>{name}</button>
      {/each}
    </div>
    <div class="not-prose flex flex-wrap items-center gap-2">
      <span class="text-sm text-muted-foreground">モデル</span>
      {#each models as b (b.name)}
        <button type="button" class={['rounded-md border px-3 py-1 font-mono text-sm', b.name === shown?.name ? 'border-green bg-green/10 text-green' : 'border-line hover:bg-line/40']} onclick={() => (chosenModel = b.model)}
          >{b.model ?? '元のモデル'}{#if b.run.state !== 'done'}<small class="ml-1 text-muted-foreground">{b.run.state}</small>{/if}</button
        >
      {/each}
    </div>
    {#if shown}
      {@const b = shown}
      {@const grid = gridOf(b.files)}
      <p class="note">run <span class="font-mono">{b.run.run}</span></p>
      {#if grid.names.length === 0}
        <p class="note">まだ回していない。</p>
      {:else}
        <table>
          <thead>
            <tr
              ><th>ファイル</th>{#each grid.cells as count (count)}<th>{Number(count).toLocaleString()} 細胞</th>{/each}</tr
            >
          </thead>
          <tbody>
            {#each grid.names as name (name)}
              <tr>
                <td><span class="font-mono">{name}</span></td>
                {#each grid.cells as count (count)}
                  {@const path = `${count}/${name}`}
                  <td
                    >{#if grid.sizes[path] !== undefined}<button type="button" class="text-green underline" onclick={() => open(b.name, path)}>開く</button> <small class="text-muted-foreground">{size(grid.sizes[path])}</small>{:else}—{/if}</td
                  >
                {/each}
              </tr>
            {/each}
          </tbody>
        </table>
      {/if}
    {/if}
  {/if}
</Card>

{#if reply && bars.length > 0}
  <Card kicker="図" title="並列数と 1 細胞あたりの VRAM" subtitle={`系列 ${input} の、測った細胞の数ごと、モデルごとの 1 細胞あたりの VRAM。`}>
    <div {@attach plot(costChart)}></div>
    {#snippet info()}
      <p>棒は、細胞ごとに持つ量と、全細胞で 1 つを共有する量を細胞の数で割ったものを積んだもの。細胞ごとに持つ量（持ち越す状態）は、下の表の書き込み量（1 刻みに VRAM へ書き戻す量）を細胞の数で割ったもの。共有する量は、下の表のカーネルのコードと定数の和を細胞の数で割ったもの。</p>
      <p>縮約で持ち越す状態が減ると下の段が下がり、カーネルが大きくなると上の段が上がる。上の段は細胞の数で割るので、並列数が増えるほど薄くなる。</p>
    {/snippet}
  </Card>
{/if}

{#if reply && models.length > 0}
  <Card kicker="表" title="1 ステップの VRAM への書き込み" moreLabel="ncu.csv と cuobjdump.txt の計算に使う列" subtitle={`系列 ${input} の、モデルと細胞の数ごとの、ncu が測った 1 ステップで VRAM へ書き込んだ量。`}>
    <table>
      <thead>
        <tr><th>モデル</th><th>細胞</th><th>書き込み量</th><th>レジスタスピル</th><th>カーネルのコード</th><th>カーネルの定数</th></tr>
      </thead>
      <tbody>
        {#each models as b (b.name)}
          {#each b.summary as row (row.cells)}
            <tr>
              <td><span class="font-mono">{b.model ?? '元のモデル'}</span></td>
              <td>{row.cells.toLocaleString()}</td>
              <td>{bytes(row.storeBytes)}</td>
              <td>{bytes(row.spillBytes)}</td>
              <td>{bytes(row.codeBytes)}</td>
              <td>{bytes(row.constBytes)}</td>
            </tr>
          {:else}
            <tr><td><span class="font-mono">{b.model ?? '元のモデル'}</span></td><td colspan="5">まだ回していない。</td></tr>
          {/each}
        {/each}
      </tbody>
    </table>
    {#snippet more()}
      {#if !detail}
        <button type="button" class="rounded-md border border-line px-3 py-1 text-sm hover:bg-line/40" onclick={() => (detail = true)}>元の列を読む</button>
      {/if}
      {#each models as b (b.name)}
        {#each b.summary as row (row.cells)}
          {#if row.ncu}
            <h3 class="font-mono">{b.model ?? '元のモデル'}・{row.cells.toLocaleString()} 細胞・ncu.csv</h3>
            <table>
              <thead><tr><th>Kernel Name</th><th>Metric Name</th><th>Metric Value</th></tr></thead>
              <tbody>
                {#each row.ncu as line, i (i)}
                  <tr><td><span class="font-mono">{line.kernel}</span></td><td><span class="font-mono">{line.metric}</span></td><td>{line.value.toLocaleString()}</td></tr>
                {/each}
              </tbody>
            </table>
          {/if}
          {#if row.sections}
            <h3 class="font-mono">{b.model ?? '元のモデル'}・{row.cells.toLocaleString()} 細胞・cuobjdump.txt</h3>
            <table>
              <thead><tr><th>Name</th><th>Size</th></tr></thead>
              <tbody>
                {#each row.sections as section (section.name)}
                  <tr><td><span class="font-mono">{section.name}</span></td><td>{section.bytes.toLocaleString()}</td></tr>
                {/each}
              </tbody>
            </table>
          {/if}
        {/each}
      {/each}
    {/snippet}
    {#snippet info()}
      <p>元データは、上の生データの各細胞の数の <code>ncu.csv</code>。ncu は途中の 1 ステップを、区画ごとのカーネル（Kernel Name が step_comp00 など）に分けて、1 行に 1 つの指標で書いている。</p>
      <p>書き込み量は、Metric Name が <code>l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum</code> の行の Metric Value を全カーネルで足したもの。レジスタスピルは、<code>l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum</code>（書き）と <code>l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum</code>（読み）の行を同じように足したもの。区画が 1 つなら足さずにそのまま。</p>
      <p>カーネルのコードと定数は、細胞の数ごとの <code>cuobjdump.txt</code> のセクションの表（Sections: の下）の、Name が <code>.text.step_comp…</code>（機械語）と <code>.nv.constant2.step_comp…</code>（コードに埋め込んだ定数）の行の Size（16 進）を全カーネルで足したもの。cuobjdump.txt と <code>ptxas.txt</code> は、XLA が書いた 1 刻みのカーネルの PTX を同じ版の ptxas でコンパイルし直したもの。モデルの係数はここに入り、細胞の数によらず全細胞で 1 つを共有する。</p>
      <p>持ち越す状態は毎ステップ書き戻すので、書き込み量がステップをまたいで持つ量にあたる。レジスタスピルは、レジスタに収まらず VRAM（local メモリ）へ逃げた量。</p>
    {/snippet}
  </Card>
{/if}
