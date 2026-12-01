<!--
  ビューアの入口と左の目次。置く画面は endpoint（中継の URL。./lib/api.ts）を渡して、このコンポーネントを置くだけにする。
  ディレクトリは画面と一対一：左の「全体」は ./overview.svelte（run と仕事の一覧）、experiments は ./experiments.svelte（宣言 config/experiments.yaml の実験 1 つのページ。タブの部品は run の置き場と同じ名前で ./runs/）、
  reports は ./reports/（実験から結果を抜き出す Svelte の report <名前>.svelte と、YAML で書く report <名前>.yaml。YAML の report の図と計算は同じ名前のディレクトリ <名前>/）。
  画面に出ない仕組み（API への口、URL の # の読み取り、描く部品、report の約束、YAML の report を描く処理）は ./lib/。
  URL の # で開くものを選ぶ：無ければ全体、#<実験の id> で実験、#<report の名前> で report（YAML の report の中の飛び先は #<名前>/<飛び先>）。
  目次・実験・run の一覧は API が組んで返し、ビューアは宣言も run の形も読まない。目次と開いているものは 5 秒ごとに読み直し、
  run が増えたときだけ図の答えを忘れて読み直させる（version）。置き方は ./viewer.test.ts が確かめる。
-->
<script lang="ts">
  import { onMount, type Component } from 'svelte';
  import { hash as readHash } from './lib/hash.svelte.ts';
  import { call, connect, forget } from './lib/api.ts';
  import type { Experiments, ExperimentView, Job, Rerun } from '../../shared/api.ts';
  import type { Report, ReportProps } from './lib/report.ts';
  import Overview from './overview.svelte';
  import Experiment from './experiments.svelte';
  import Page from './lib/yaml-page.svelte';
  import { parsePage } from './lib/yaml-page.ts';

  /** Svelte の report ./reports/<名前>.svelte。module の report が道案内の一文と読む実験を出す。 */
  const SVELTE_REPORTS = import.meta.glob<{ default: Component<ReportProps>; report: Report }>('./reports/*.svelte', { eager: true });
  /** YAML の report ./reports/<名前>.yaml（宣言の文字列）。 */
  const YAML_REPORTS = import.meta.glob<string>('./reports/*.yaml', { eager: true, query: '?raw', import: 'default' });
  /** YAML の report の図 ./reports/<名前>/figures.svelte（図の名前 name を受けて描く）。 */
  const FIGURES = import.meta.glob<{ default: Component<{ name: string }> }>('./reports/*/figures.svelte', { eager: true });

  /** パス ./reports/<名前>.<拡張子> から report の名前。 */
  const nameOf = (path: string) => path.replace(/^\.\/reports\/|\.(svelte|yaml)$/g, '');
  const svelteReports = Object.entries(SVELTE_REPORTS).map(([path, m]) => ({ name: nameOf(path), ...m.report, page: m.default }));
  const yamlReports = Object.entries(YAML_REPORTS).map(([path, source]) => ({
    name: nameOf(path),
    description: parsePage(source).description,
    source,
    figures: FIGURES[`./reports/${nameOf(path)}/figures.svelte`]?.default,
  }));

  /** 中継の URL（{ op, body } を POST すると API の口 op の答えを返す）。 */
  let { endpoint }: { endpoint: string } = $props();
  // svelte-ignore state_referenced_locally
  connect(endpoint);

  /** 状態を見に行く間隔（ms） */
  const POLL = 5000;

  /** 実験の目次（読み直すたびに入れ替わる）。 */
  let nav = $state.raw<Experiments | null>(null);
  /** 開いているものが読む実験（実験ならそれ 1 つ、Svelte の report なら report.experiments の順）。読み直すたびに入れ替わる。 */
  let views = $state.raw<ExperimentView[]>([]);
  /** 読み直した回数（仕事の一覧を読み直す合図）。 */
  let ticks = $state(0);
  /** 完成した run の数。増えたら図の答えを忘れて読み直させる。 */
  let version = $state(0);
  let error = $state('');

  /** URL の # の頭（実験の id か report の名前）。 */
  const opened = $derived(readHash().split('/')[0]);
  const experiment = $derived(nav?.experiments.find(e => e.id === opened));
  const svelteReport = $derived(svelteReports.find(r => r.name === opened));
  const yamlReport = $derived(yamlReports.find(r => r.name === opened));

  /** # の頭が読む実験の id。 */
  function wanted(current: Experiments, head: string): string[] {
    if (current.experiments.some(e => e.id === head)) return [head];
    return svelteReports.find(r => r.name === head)?.experiments ?? [];
  }

  /** 目次と開いているものが読む実験を読み直す。run が増えていれば図の答えを忘れる。 */
  async function refresh(): Promise<void> {
    const current = await call('experiments', {});
    if (current.runs !== version) {
      forget();
      version = current.runs;
    }
    nav = current;
    views = await Promise.all(wanted(current, readHash().split('/')[0]).map(id => call('experiment', { experiment: id })));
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
  // 開くものを替えたらすぐ読む
  $effect(() => {
    void opened;
    void read();
  });

  /** 回し直しの目安（実験の名前の下に薄く出す）。置き場ごとの回した数と全部の数（使わない置き場は —）と、回した run の計算にかかった時間の和。 */
  function rerunText({ seconds, places }: Rerun): string {
    const counts = Object.entries(places).map(([place, { done, total }]) => `${place} ${total === 0 ? '–' : `${done}/${total}`}`);
    const time = seconds < 90 ? `${Math.round(seconds)}秒` : `${Math.round(seconds / 60)}分`;
    return `${counts.join(' ')} ${time}`;
  }

  /** 左の目次の二つ。宣言の実験をそのまま見る experiments と、Svelte と YAML の report を名前の順にまとめた reports。 */
  const layers = $derived([
    { title: 'experiments', note: '宣言の実験をそのまま見る', items: (nav?.experiments ?? []).map(e => ({ name: e.id, description: e.description, note: rerunText(e.rerun) })) },
    { title: 'reports', note: '実験から結果をまとめる', items: [...svelteReports, ...yamlReports].sort((a, b) => a.name.localeCompare(b.name)) },
  ]);
  /** 全体を開いているか。 */
  const home = $derived(!layers.some(l => l.items.some(i => i.name === opened)));

  /** 開いているものの実験が読めているか。 */
  const ready = $derived((ids: string[]) => ids.length === views.length && ids.every((id, k) => views[k]?.id === id));
</script>

<div class="wide-book">
  <div class="with-sidebar">
    <aside class="sidebar">
      {#if error}<p class="note" aria-live="polite">停止：{error}</p>{/if}
      <a href="#all" class={['text-sm', home ? 'font-semibold text-green' : 'text-muted-foreground hover:text-green']}>全体</a>
      {#if nav}<p class="note">計算中 {nav.running} 件、run {nav.runs} 本。{POLL / 1000} 秒ごとに読み直す。</p>{/if}
      {#each layers as layer (layer.title)}
        <section>
          <h3>{layer.title} <small class="font-normal text-neutral">{layer.note}</small></h3>
          <ol class="flex flex-col gap-0.5 text-sm">
            {#each layer.items as item (item.name)}
              {@const on = item.name === opened}
              <li>
                <a href={`#${item.name}`} title={item.description || undefined} class={['block rounded-md px-2 py-1 font-mono leading-6', on ? 'bg-green/10 font-semibold text-green' : 'text-ink hover:bg-line/40']}
                  >{item.name}{#if 'note' in item && item.note}<small class="-mx-2 block overflow-hidden px-0.5 font-sans text-[9px] leading-4 font-normal tracking-tighter text-ellipsis whitespace-nowrap text-subtle">{item.note}</small>{/if}</a
                >
              </li>
            {/each}
          </ol>
        </section>
      {/each}
    </aside>

    <div class="flex min-w-0 flex-col gap-6">
      {#if yamlReport}
        <h2 class="!mt-0 font-mono">{yamlReport.name}</h2>
        <Page source={yamlReport.source} id={yamlReport.name}>
          {#snippet figure(name: string)}
            {@const Draw = yamlReport.figures}
            {#if Draw}<Draw {name} />{:else}<p class="note">図 {name} を描く reports/{yamlReport.name}/figures.svelte が無い。</p>{/if}
          {/snippet}
        </Page>
      {:else if !nav}
        <p class="note">目次を読んでいる。</p>
      {:else if experiment}
        {#if ready([experiment.id])}
          {#key experiment.id}<Experiment view={views[0]!} {version} measures={nav.measures} />{/key}
        {:else}
          <p class="note">実験を読んでいる。</p>
        {/if}
      {:else if svelteReport}
        {@const ReportPage = svelteReport.page}
        <header>
          <h2 class="!mt-0 font-mono">{svelteReport.name}</h2>
          <p>{svelteReport.description}</p>
        </header>
        {#if ready(svelteReport.experiments)}
          {#key svelteReport.name}<ReportPage {views} {version} measures={nav.measures} />{/key}
        {:else}
          <p class="note">実験 {svelteReport.experiments.join('・')} を読んでいる。</p>
        {/if}
      {:else}
        <Overview tick={ticks} measures={nav.measures} {launch} />
      {/if}
    </div>
  </div>
</div>
