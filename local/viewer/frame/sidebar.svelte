<!-- 左の目次。どのページにも出る枠：全体（registry.svelte）への口と、pages/ と同じ並びの木（群 → 実験、最後に theory）だけを並べる。
  ページの中の節や run の一覧は出さない。何をどう見せるかは実験群ごとのページが決める。 -->
<script lang="ts">
  import type { Experiments } from '../../../shared/api.ts';

  let {
    nav,
    error,
    poll,
    experiment,
    theory,
    theoryDescription,
  }: {
    nav: Experiments | null;
    error: string;
    /** 読み直す間隔 [ms]。 */
    poll: number;
    /** 開いている実験。 */
    experiment: string | undefined;
    /** theory のページを開いているか。 */
    theory: boolean;
    /** theory の宣言の道案内。 */
    theoryDescription: string;
  } = $props();
</script>

<aside class="sidebar">
  {#if error}<p class="note" aria-live="polite">停止：{error}</p>{/if}
  <a href="#all" class={['text-sm', experiment || theory ? 'text-muted-foreground hover:text-green' : 'font-semibold text-green']}>全体</a>
  {#if nav}<p class="note">計算中 {nav.running} 件、run {nav.runs} 本。{poll / 1000} 秒ごとに読み直す。</p>{/if}
  {#each nav?.groups ?? [] as group (group.name)}
    <section>
      <h3>{group.name} <small class="font-normal text-neutral">{group.description}</small></h3>
      <ol class="flex flex-col gap-0.5 text-sm">
        {#each group.experiments as e (e.id)}
          {@const on = e.id === experiment}
          <li>
            <a href={`#${e.id}`} class={['block rounded-md px-2 py-1 font-mono leading-6', on ? 'bg-green/10 font-semibold text-green' : 'text-ink hover:bg-line/40']}>{e.id}</a>
          </li>
        {/each}
      </ol>
    </section>
  {/each}
  <section>
    <h3>theory <small class="font-normal text-neutral">{theoryDescription}</small></h3>
    <ol class="flex flex-col gap-0.5 text-sm">
      <li>
        <a href="#theory" class={['block rounded-md px-2 py-1 font-mono leading-6', theory ? 'bg-green/10 font-semibold text-green' : 'text-ink hover:bg-line/40']}>theory</a>
      </li>
    </ol>
  </section>
</aside>
