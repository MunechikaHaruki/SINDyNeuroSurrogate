<!--
  ビューアの入口。置く画面は endpoint（中継の URL。./api.ts）を渡して、このコンポーネントを置くだけにする。
  URL の # で開くものを選ぶ：無ければ全体（比べ方・仕事・run の一覧 ./frame/registry.svelte）、#<実験> で実験、#theory で式と導出のページ。
  実験は枠（./frame/experiment.svelte。説明と設定）の下に、その群のページ ./pages/<群>.svelte（研究コードの宣言の群と同じ名前）を置く。
  群のページは確かめたいことに合わせて描き、module の experiments に実験の id → 何を回して何を見るかの一文を持つ。
  目次・実験・run の一覧は API が組んで返し、ビューアは宣言も run の形も読まない。目次と開いている実験は 5 秒ごとに読み直し、
  run が増えたときだけ図の答えを忘れて読み直させる（version）。置き方は ./viewer.test.ts が確かめる。
-->
<script lang="ts">
  import { onMount, type Component } from 'svelte';
  import { hash as readHash } from './frame/hash.svelte.ts';
  import { call, connect, forget } from './api.ts';
  import type { Experiments, ExperimentView, Job } from '../../shared/api.ts';
  import Registry from './frame/registry.svelte';
  import Experiment, { type ExperimentProps } from './frame/experiment.svelte';
  import Sidebar from './frame/sidebar.svelte';

  import Page from './theory/page.svelte';
  import TheoryFigures from './theory/figures.svelte';
  import { parsePage } from './theory/page.ts';

  /** theory のページの宣言（その図は ./theory/figures.svelte）。 */
  import THEORY from './theory/theory.yaml?raw';

  /** 群のページ ./pages/<群>.svelte。実験の説明 experiments を module から出す。 */
  const GROUPS = import.meta.glob<{ default: Component<ExperimentProps>; experiments: Record<string, string> }>('./pages/*.svelte', { eager: true });

  /** 中継の URL（{ op, body } を POST すると API の口 op の答えを返す）。 */
  let { endpoint }: { endpoint: string } = $props();
  // svelte-ignore state_referenced_locally
  connect(endpoint);

  /** 状態を見に行く間隔（ms） */
  const POLL = 5000;

  /** 実験の目次（読み直すたびに入れ替わる）。 */
  let nav = $state.raw<Experiments | null>(null);
  /** 開いている実験（読み直すたびに入れ替わる）。 */
  let view = $state.raw<ExperimentView | null>(null);
  /** 読み直した回数（仕事の一覧を読み直す合図）。 */
  let ticks = $state(0);
  /** 完成した run の数。増えたら図の答えを忘れて読み直させる。 */
  let version = $state(0);
  let error = $state('');

  /** URL の # の、実験と run。 */
  const hash = $derived(readHash());
  const all = $derived(nav?.groups.flatMap(g => g.experiments) ?? []);
  const experiment = $derived(all.find(e => e.id === hash.split('/')[0]));
  /** 目次と開いている実験を読み直す。run が増えていれば図の答えを忘れる。 */
  async function refresh(): Promise<void> {
    const current = await call('experiments', {});
    if (current.runs !== version) {
      forget();
      version = current.runs;
    }
    nav = current;
    const id = readHash().split('/')[0];
    view = current.groups.some(g => g.experiments.some(e => e.id === id)) ? await call('experiment', { experiment: id }) : null;
    ticks += 1;
    error = '';
  }

  /** 仕事を起こして状態を読み直す。 */
  async function launch(job: Job): Promise<void> {
    try {
      await call('launch', { job });
      await refresh();
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
  }

  const read = () => refresh().catch(e => (error = e instanceof Error ? e.message : String(e)));
  onMount(() => {
    const timer = setInterval(read, POLL);
    return () => clearInterval(timer);
  });
  /** 開いている実験の id（目次を読み直しても、id が変わらなければ変わらない）。 */
  const openedId = $derived(experiment?.id);
  // 実験を開き直したらすぐ読む
  $effect(() => {
    void openedId;
    void read();
  });

  /** 開いている実験の実験群のページと、実験の説明（ページの experiments から引く）。 */
  const group = $derived(view ? GROUPS[`./pages/${view.group}.svelte`] : undefined);
  const description = $derived(view && group ? group.experiments[view.id] : undefined);
  /** theory のページを開いているか（#theory か #theory/<飛び先>）。 */
  const theory = $derived(hash.split('/')[0] === 'theory');
  /** theory の宣言の道案内（左の目次に出す）。 */
  const THEORY_DESCRIPTION = parsePage(THEORY).description;
</script>

<div class="wide-book">
  <div class="with-sidebar">
    <Sidebar {nav} {error} poll={POLL} {theory} theoryDescription={THEORY_DESCRIPTION} experiment={experiment?.id} />

    <div class="flex min-w-0 flex-col gap-6">
      {#if theory}
        <h2 class="!mt-0 font-mono">theory</h2>
        <Page source={THEORY} id="theory">
          {#snippet figure(name: string)}<TheoryFigures {name} />{/snippet}
        </Page>
      {:else if !experiment}
        {#if nav}<Registry tick={ticks} measures={nav.measures} {launch} />{/if}
      {:else if !view || view.id !== experiment.id || !nav}
        <p class="note">実験を読んでいる。</p>
      {:else}
        {#key experiment.id}
          {#if group}
            {@const GroupPage = group.default}
            <Experiment {view} {description} />
            <GroupPage {view} {version} measures={nav.measures} />
          {:else}
            <p class="note">群 {view.group} のページ pages/{view.group}.svelte が無い。</p>
            <Experiment {view} description={undefined} />
          {/if}
        {/key}
      {/if}
    </div>
  </div>
</div>
