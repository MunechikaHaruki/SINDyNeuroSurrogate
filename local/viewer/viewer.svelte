<!--
  ビューアの入口と左の目次。置く画面は endpoint（中継の URL。./lib/app/api.ts）を渡して、このコンポーネントを置くだけにする。
  ディレクトリは画面と一対一：experiments は ./experiments.svelte（宣言 config/experiments.yaml の実験 1 つのページ。タブの部品は run の置き場と同じ名前で ./runs/）、
  reports は ./reports/（実験から結果を抜き出す Svelte の report <名前>.svelte と、人が文章を書く svx の report <名前>.svx。svx の report が置く図と計算は同じ名前のディレクトリ <名前>/。
  svx の report は一段のディレクトリ <まとまり>/ に束ねてよく、目次はまとまりごとに字下げして並べる。まとまりには、人が書く文章を持たず実験も読まない Svelte のページ <まとまり>/<名前>.svelte も置け、計算は同じ名前のディレクトリ）。
  画面に出ない仕組み（API への口、URL の # の読み取り、選び方、report の約束）は ./lib/app/、描く部品（Plot、色、数式、カードと枠）は ./lib/draw/、静的な模式図は ./lib/diagrams/。
  URL の # で開くものを選ぶ：無いか当たらなければ最初の実験、#<実験の id> で実験、#<report の名前> で report。
  目次と実験は API が組んで返し、ビューアは宣言も run の形も読まない。目次と開いているものは 5 秒ごとに読み直し、
  run が増えたときだけ図の答えを忘れて読み直させる（version）。置き方は ./viewer.test.ts が確かめる。
-->
<script lang="ts">
  import { onMount, type Component, type Snippet } from 'svelte';
  import { parse } from 'yaml';
  import { hash as readHash } from './lib/app/hash.svelte.ts';
  import { call, connect, forget } from './lib/app/api.ts';
  import type { ExperimentView, Experiments, Rerun } from '../../shared/api/experiments.ts';
  import type { SvxMeta, Page, Report, ReportProps } from './lib/app/report.ts';
  import Experiment from './experiments.svelte';
  import Deck from './lib/draw/deck.svelte';

  /** Svelte の report ./reports/<名前>.svelte。module の report が道案内の一文と読む実験を出す。 */
  const SVELTE_REPORTS = import.meta.glob<{ default: Component<ReportProps>; report: Report }>('./reports/*.svelte', { eager: true });
  /** まとまりの中の Svelte のページ ./reports/<まとまり>/<名前>.svelte。module の page が道案内の一文を出す。 */
  const SVELTE_PAGES = import.meta.glob<{ default: Component; page: Page }>('./reports/*/*.svelte', { eager: true });
  /** svx の report ./reports/<名前>.svx と ./reports/<まとまり>/<名前>.svx を読み込む関数。開いたときだけ呼ぶ。 */
  const SVX_REPORTS = import.meta.glob<{ default: Component }>(['./reports/*.svx', './reports/*/*.svx']);
  /** 同じ svx の原文。目次は frontmatter だけを読み、本体（と置く図の計算）は開いたときに読み込む。 */
  const SVX_SOURCES = import.meta.glob<string>(['./reports/*.svx', './reports/*/*.svx'], { eager: true, query: '?raw', import: 'default' });
  /** svx の原文の frontmatter（--- で囲んだ先頭の YAML）。 */
  const frontmatter = (source: string) => parse(source.split(/^---$/m)[1] ?? '') as SvxMeta;

  /** パス ./reports/[<まとまり>/]<名前>.<拡張子> から report の名前と、まとまり（直下なら空）。 */
  function placeOf(path: string): { name: string; group: string } {
    const parts = path.replace(/^\.\/reports\/|\.(svelte|svx)$/g, '').split('/');
    return { name: parts.at(-1)!, group: parts.length > 1 ? parts[0]! : '' };
  }
  const svelteReports = Object.entries(SVELTE_REPORTS).map(([path, m]) => ({ ...placeOf(path), ...m.report, page: m.default }));
  // 直下の report の図のディレクトリ（./reports/<名前>/）の部品も同じ形に当たるので、page を出すものだけを取る
  const sveltePages = Object.entries(SVELTE_PAGES)
    .filter(([, m]) => m.page !== undefined)
    .map(([path, m]) => ({ ...placeOf(path), ...m.page, page: m.default }));
  const svxReports = Object.entries(SVX_REPORTS).map(([path, load]) => ({ ...placeOf(path), ...frontmatter(SVX_SOURCES[path]!), load }));

  /**
   * 中継の URL（{ op, body } を POST すると API の口 op の答えを返す）。置く画面は、左の目次の末尾に足す節 aside と、
   * 開いているものの代わりに本文へ描くもの main を渡せる（main があれば目次のどれも開いていない扱い）。
   */
  let { endpoint, aside, main }: { endpoint: string; aside?: Snippet; main?: Snippet } = $props();
  // svelte-ignore state_referenced_locally
  connect(endpoint);

  /** 状態を見に行く間隔（ms） */
  const POLL = 5000;

  /** 実験の目次（読み直すたびに入れ替わる）。 */
  let nav = $state.raw<Experiments | null>(null);
  /** 開いているものが読む実験（実験ならそれ 1 つ、Svelte の report なら report.experiments の順）。読み直すたびに入れ替わる。 */
  let views = $state.raw<ExperimentView[]>([]);
  /** 完成した run の数。増えたら図の答えを忘れて読み直させる。 */
  let version = $state(0);
  let error = $state('');

  /** URL の # の頭（実験の id か report の名前）。どれにも当たらなければ最初の実験。 */
  function openedOf(current: Experiments | null, head: string): string {
    const known = current?.experiments.some(e => e.id === head) || [...svelteReports, ...sveltePages, ...svxReports].some(r => r.name === head);
    return known ? head : (current?.experiments[0]?.id ?? head);
  }
  const opened = $derived(openedOf(nav, readHash().split('/')[0]));
  const experiment = $derived(nav?.experiments.find(e => e.id === opened));
  const svelteReport = $derived(svelteReports.find(r => r.name === opened));
  const svxReport = $derived(svxReports.find(r => r.name === opened));
  const sveltePage = $derived(sveltePages.find(r => r.name === opened));

  /** # の頭が読む実験の id。 */
  function wanted(current: Experiments, head: string): string[] {
    if (current.experiments.some(e => e.id === head)) return [head];
    return svelteReports.find(r => r.name === head)?.experiments ?? [];
  }

  /** 読み直した答えの中身が前と同じなら、前のものを返す（同じ中身で図を描き直させない）。 */
  const keep = <T,>(before: T, next: T): T => (JSON.stringify(before) === JSON.stringify(next) ? before : next);

  /** 目次と開いているものが読む実験を読み直す。run が増えていれば図の答えを忘れる。 */
  async function refresh(): Promise<void> {
    const current = await call('experiments', {});
    if (current.runs !== version) {
      forget();
      version = current.runs;
    }
    nav = keep(nav, current);
    const next = await Promise.all(wanted(current, openedOf(current, readHash().split('/')[0])).map(id => call('experiment', { experiment: id })));
    views = keep(views, next);
    error = '';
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

  /** 左の目次の二つ。宣言の実験をそのまま見る experiments と、Svelte と svx の report を、直下を先に、まとまりごとに名前の順に並べた reports。 */
  const layers = $derived([
    { title: 'experiments', note: '宣言の実験をそのまま見る', items: (nav?.experiments ?? []).map(e => ({ name: e.id, group: '', description: e.description, note: rerunText(e.rerun) })) },
    {
      title: 'reports',
      note: '実験から結果をまとめる',
      items: [...svelteReports, ...sveltePages, ...svxReports].sort((a, b) => a.group.localeCompare(b.group) || a.name.localeCompare(b.name)),
    },
  ]);

  /** 開いているものの実験が読めているか。 */
  const ready = $derived((ids: string[]) => ids.length === views.length && ids.every((id, k) => views[k]?.id === id));
</script>

<div class="wide-book">
  <div class="with-sidebar">
    <aside class="sidebar">
      {#if error}<p class="note" aria-live="polite">停止：{error}</p>{/if}
      {#if nav}<p class="note">計算中 {nav.running} 件、run {nav.runs} 本。{POLL / 1000} 秒ごとに読み直す。</p>{/if}
      {#each layers as layer (layer.title)}
        <section>
          <h3>{layer.title} <small class="font-normal text-neutral">{layer.note}</small></h3>
          <ol class="flex flex-col gap-0.5 text-sm">
            {#each layer.items as item, k (item.name)}
              {@const on = !main && item.name === opened}
              {#if item.group && item.group !== layer.items[k - 1]?.group}
                <li class="mt-1.5 px-2 font-mono text-xs text-subtle">{item.group}/</li>
              {/if}
              <li class={item.group ? 'ml-3 border-l border-line pl-1' : ''}>
                <a href={`#${item.name}`} title={item.description || undefined} class={['block rounded-md px-2 py-1 font-mono leading-6', on ? 'bg-green/10 font-semibold text-green' : 'text-ink hover:bg-line/40']}
                  >{item.name}{#if 'note' in item && item.note}<small class="-mx-2 block overflow-hidden px-0.5 font-sans text-[9px] leading-4 font-normal tracking-tighter text-ellipsis whitespace-nowrap text-subtle">{item.note}</small>{/if}</a
                >
              </li>
            {/each}
          </ol>
        </section>
      {/each}
      {@render aside?.()}
    </aside>

    <div class="flex min-w-0 flex-col gap-6">
      {#if main}
        {@render main()}
      {:else if sveltePage}
        {@const SveltePage = sveltePage.page}
        <header>
          <h2 class="!mt-0 font-mono"><span class="font-normal text-subtle">{sveltePage.group}/</span>{sveltePage.name}</h2>
          <p>{sveltePage.description}</p>
        </header>
        {#key sveltePage.name}<SveltePage />{/key}
      {:else if svxReport?.slides}
        {#key svxReport.name}
          {#await svxReport.load()}<p class="note">読み込んでいる。</p>{:then { default: SvxPage }}<Deck name={svxReport.name}><SvxPage /></Deck>{/await}
        {/key}
      {:else if svxReport}
        <header>
          <h2 class="!mt-0 font-mono">
            {#if svxReport.group}<span class="font-normal text-subtle">{svxReport.group}/</span>{/if}{svxReport.name}
          </h2>
          {#if svxReport.title}<p class="font-semibold">{svxReport.title}</p>{/if}
          {#if svxReport.author || svxReport.venue}<p class="note">{[svxReport.author, svxReport.venue].filter(Boolean).join('、')}</p>{/if}
        </header>
        <article class="prose-column w-full min-w-0">
          {#key svxReport.name}
            {#await svxReport.load()}<p class="note">読み込んでいる。</p>{:then { default: SvxPage }}<SvxPage />{/await}
          {/key}
        </article>
        {#if svxReport.sources?.length}
          <section>
            <h3>原典</h3>
            <ul>
              {#each svxReport.sources as s (s)}
                <li><a href={s.startsWith('10.') ? `https://doi.org/${s}` : s}>{s}</a></li>
              {/each}
            </ul>
          </section>
        {/if}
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
      {/if}
    </div>
  </div>
</div>
