<!-- GPU の実測の部品。実験の GPU の実測を、系列 × モデルごとに、いちばん多い細胞の数で、持ち越す状態（VRAM）の量、レジスタ、速さの表にする（読み方は bench.ts）。実験のページが bench のタブに置く。 -->
<script lang="ts">
  import { untrack } from 'svelte';
  import type { ExperimentView } from '../../../shared/api/experiments.ts';
  import Card from '../lib/draw/Card.svelte';
  import { baseOf, bytes, cellCountsOf, loadBenches, ratio, rowOf, stateCount, times, type SeriesBench } from './bench.ts';

  let { view, version }: { view: ExperimentView; version: number } = $props();
  let loaded = $state<SeriesBench[]>([]);
  let error = $state('');

  /** 済んだ実測の名前。実験を読み直しても、済んだものが増えなければ変わらない。 */
  let doneKey = $derived(
    `${view.id}\n${view.benches
      .filter(b => b.state === 'done')
      .map(b => b.name)
      .join('\n')}`,
  );
  $effect(() => {
    void doneKey;
    const current = untrack(() => view);
    void version;
    loaded = [];
    if (current.benches.length === 0) return;
    let stale = false;
    error = '';
    loadBenches(current)
      .then(result => {
        if (!stale) loaded = result;
      })
      .catch(e => {
        if (!stale) error = `GPU の実測を読めない：${e instanceof Error ? e.message : String(e)}`;
      });
    return () => {
      stale = true;
    };
  });

  /** 系列で比べる細胞の数：どのモデルでも測った中でいちばん多いもの。 */
  function cellsOf(entry: SeriesBench): number {
    return cellCountsOf(entry.sets).at(-1) ?? 0;
  }
</script>

<Card kicker="図" title="GPU の実測" subtitle="系列 × モデルごとに、いちばん多い細胞の数での状態の量、レジスタ、速さ。">
  {#if view.benches.length === 0}
    <p class="note">この実験は GPU の実測を持たない。</p>
  {:else}
    {#if error}<p class="note" aria-live="polite">停止：{error}</p>{/if}
    <p class="note">済み {view.benches.filter(b => b.state === 'done').length} / {view.benches.length}。</p>
    <table>
      <thead>
        <tr><th>系列</th><th>細胞</th><th>モデル</th><th>持ち越す状態</th><th>VRAM（状態）</th><th>レジスタ / スレッド</th><th>速さ</th></tr>
      </thead>
      <tbody>
        {#each loaded as entry (entry.series)}
          {@const cells = cellsOf(entry)}
          {@const base = baseOf(entry.sets, cells)}
          {#each entry.sets as set, i (set.label)}
            {@const row = rowOf(set, cells)}
            <tr>
              {#if i === 0}<td rowspan={entry.sets.length}><span class="font-mono">{entry.series}</span></td><td rowspan={entry.sets.length}>{cells.toLocaleString()}</td>{/if}
              <td><span class="font-mono">{set.label}</span></td>
              <td>{row ? stateCount(row) : '—'}</td>
              <td>{bytes(row?.vram_state_bytes)}</td>
              <td>{row?.registers_per_thread ?? '—'}</td>
              <td>{times(ratio(base?.wall_s, row?.wall_s))}</td>
            </tr>
          {/each}
        {/each}
      </tbody>
    </table>
  {/if}
  {#snippet info()}<p>速さは同じ系列の元のモデルを 1 とした倍率。発火の一致は実験の問いでないので、一致の表は出さない。</p>{/snippet}
</Card>
