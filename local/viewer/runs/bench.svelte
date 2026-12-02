<!-- GPU の実測の部品。実験の GPU の実測を系列とモデルのボタンで 1 本ずつ切り替えて（inputs の入力の選び方と同じ）、run に置いたツールの出力そのもの（細胞の数/ファイル）へのリンクで並べる。図はまだ置かない。実験のページが bench のタブに置く。 -->
<script lang="ts">
  import type { BenchReply } from '../../../shared/api/bench.ts';
  import { ask } from '../lib/app/api.ts';
  import Card from '../lib/draw/Card.svelte';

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

  $effect(() => {
    const body = { experiment };
    void version;
    let stale = false;
    reply = null;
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

  /** ファイルの中身を開くリンク先。JSON と CSV はブラウザがそのまま見せる文字にする。 */
  function href(text: string): string {
    return URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  }

  /** 実測 1 本のファイルを、ファイルの名前 × 細胞の数の表にする（パスは `<細胞の数>/<ファイルの名前>`）。 */
  function gridOf(files: Record<string, string>): { cells: string[]; names: string[] } {
    const cells: string[] = [];
    const names: string[] = [];
    for (const path of Object.keys(files)) {
      const [count, name] = path.split('/');
      if (!cells.includes(count)) cells.push(count);
      if (!names.includes(name)) names.push(name);
    }
    return { cells, names };
  }

  /** 中身の大きさの文字。 */
  function size(text: string): string {
    return text.length >= 1024 ? `${(text.length / 1024).toFixed(1)} KB` : `${text.length} B`;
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
        <button type="button" class={['rounded-md border px-3 py-1 font-mono text-sm', b.name === shown?.name ? 'border-green bg-green/10 text-green' : 'border-line hover:bg-line/40']} onclick={() => (chosenModel = b.model)}>{b.model ?? '元のモデル'}{#if b.run.state !== 'done'}<small class="ml-1 text-muted-foreground">{b.run.state}</small>{/if}</button>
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
              <tr><th>ファイル</th>{#each grid.cells as count (count)}<th>{Number(count).toLocaleString()} 細胞</th>{/each}</tr>
            </thead>
            <tbody>
              {#each grid.names as name (name)}
                <tr>
                  <td><span class="font-mono">{name}</span></td>
                  {#each grid.cells as count (count)}
                    {@const text = b.files[`${count}/${name}`]}
                    <td>{#if text !== undefined}<a href={href(text)} target="_blank" rel="noopener">開く</a> <small class="text-muted-foreground">{size(text)}</small>{:else}—{/if}</td>
                  {/each}
                </tr>
              {/each}
            </tbody>
          </table>
      {/if}
    {/if}
  {/if}
</Card>