<!-- run の一覧のページ（実験を選んでいないとき）。比べ方の物差し、計算中と失敗の仕事、計算する機械の runs/ の全 run。 -->
<script lang="ts" module>
  import type { Experiments, Job, JobState, RegistryReply, RunKind } from '../../shared/api.ts';

  /** run の置き場（runs/ の直下）。左の目次と URL と同じ名前で絞る。 */
  const PLACES: RunKind[] = ['parts', 'models', 'inputs', 'bench'];

  /** 仕事の状態の読み方。 */
  const JOB_LABEL: Record<JobState['state'], string> = { running: '計算中', done: '済み', failed: '失敗' };

  /** 仕事を一行で言う。 */
  function jobLabel(job: Job): string {
    return job.spec.replace(/\.json$/, '');
  }
</script>

<script lang="ts">
  import Card from './lib/Card.svelte';
  import { call } from './lib/api.ts';
  import { later } from './lib/selection.svelte.ts';

  let { tick, measures, launch }: { tick: number; measures: Experiments['measures']; launch: (job: Job) => void } = $props();

  /** run の一覧と仕事。読み直すたびに入れ替わる。 */
  let reply = $state.raw<RegistryReply | string>();
  $effect(() => {
    void tick;
    return later(
      () => call('registry', {}),
      value => (reply = value),
    );
  });

  let place = $state<RunKind | 'all'>('all');
  let runs = $derived(typeof reply === 'object' ? reply.runs : []);
  let shownRuns = $derived(place === 'all' ? runs : runs.filter(r => r.place === place));
  /** 計算中と失敗の仕事。済んだ仕事は出さない。 */
  let shownJobs = $derived(typeof reply === 'object' ? reply.jobs.filter(j => j.state !== 'done') : []);
</script>

{#if typeof reply === 'string'}<p class="note" aria-live="polite">停止：{reply}</p>{/if}
<div class="flex flex-col gap-4">
  <Card kicker="物差し" title="比べ方" subtitle="置き換えたモデルの発火を元のモデルと比べる物差し">
    <table>
      <thead><tr><th>物差し</th><th>値</th></tr></thead>
      <tbody>
        <tr><td>発火が一致したとみなす幅 Δ</td><td>± {measures.coincidenceWindow} ms</td></tr>
        <tr><td>発火の時刻まで合うとみなす線</td><td>Γ ≥ {measures.gammaLine}</td></tr>
      </tbody>
    </table>
  </Card>
  <Card kicker="仕事" title="計算中と失敗" subtitle={shownJobs.length > 0 ? `${shownJobs.length} 件` : 'いま回っているものも、失敗したものも無い'}>
    {#each shownJobs as job (job.started)}
      <figure>
        <figcaption>{jobLabel(job.job)} <small>{JOB_LABEL[job.state]}・{job.started.slice(0, 19).replace('T', ' ')}</small></figcaption>
        <pre>{job.log.join('\n')}</pre>
        {#if job.state === 'failed'}
          <button type="button" onclick={() => launch(job.job)}>もう一度回す</button>
        {/if}
      </figure>
    {/each}
    {#snippet info()}
      <p>操作盤から起こした仕事は、計算する機械の <code>runs/.jobs/</code> に、仕事の中身・pid・ログ・終了コードを置く。プロセスが生きていれば計算中、終了コードが 0 なら済み、それ以外か終わりを書かずに消えたものは失敗。ログは末尾の 30 行。もう一度回すと、同じ仕事の失敗の記録は消える。</p>
    {/snippet}
  </Card>
  <Card kicker="一覧" title="runs/ の run" subtitle={`${shownRuns.length} 本（新しい順）。名前はどの実験にも当たらない run だけ、回したときの名前で出す`}>
    {#snippet controls()}
      <label class="control">
        <span>置き場</span>
        <select bind:value={place}>
          <option value="all">all</option>
          {#each PLACES as name (name)}<option value={name}>{name}</option>{/each}
        </select>
      </label>
    {/snippet}
    <table>
      <thead><tr><th>置き場</th><th>名前</th><th>作った日時</th><th>場所</th></tr></thead>
      <tbody>
        {#each shownRuns as run (run.id)}
          <tr>
            <td class="font-mono">{run.place}</td>
            <td
              >{#if run.name}{run.name}{:else}<small>実験に無い：{run.given}</small>{/if}</td
            >
            <td>{run.created.slice(5, 16).replace('T', ' ')}</td>
            <td><code>{run.id}</code></td>
          </tr>
        {/each}
      </tbody>
    </table>
  </Card>
</div>
