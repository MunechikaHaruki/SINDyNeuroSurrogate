<!--
  スライドの枠。svx の report のうち frontmatter に slides: true を持つものを、本文の --- （mdsvex が <hr> にする）で区切り、16:9 のスライドを縦に並べて見せる。
  見た目は beamer の既定のテーマに寄せる（構造の色は beamer の structure の青、箇条書きは青い三角）。
  1 枚目が # の題で始まれば表紙（中央寄せ）にする。本文のスライドは ## を左上の見出しにし、右下に番号を置く（表紙には置かない）。飾りは置かない。<div class="cols"> で 2 段組み、<strong> は beamer の alert の赤。
  F で全画面の発表になり、← → でめくる。URL の #<名前>/<番号>（1 始まり）で何枚目かを指す。PDF は reports/slide/export.ts がスライドを 1 枚ずつ撮って綴じる。
  原稿は、スライドごとに <aside> の中に書く（前後に空行）。スライドには出さず、すぐ下に並べ、左のボタン（読む長さを添える）でその 1 枚だけを、全画面にせずに読む。V で全画面にして、frontmatter の voice の声（VOICEVOX。../app/voice.ts）が今のスライドから原稿を読み、字幕を出し、読み終えたらめくる。
  区切りの前には空行を置く（--- の直前が文の行だと、Markdown は見出しにしてしまう）。
-->
<script lang="ts">
  import { onMount, type Snippet } from 'svelte';
  import { hash as readHash } from '../app/hash.svelte.ts';
  import { narrator, sentences, type Voice } from '../app/voice.ts';
  import { PALETTE } from './palette.ts';

  /** beamer の既定のテーマの structure の色（rgb 0.2, 0.2, 0.7）と alert の色（red）。 */
  const BEAMER_STRUCTURE = 'rgb(51 51 179)';
  const BEAMER_ALERT = 'rgb(255 0 0)';

  /** 原稿の無いスライドを、読み上げの途中で見せておく時間 [ms]。 */
  const SILENT = 2000;

  /** name は report の名前（URL の # の頭）、voice は原稿を読み上げる声（無ければ読み上げない）、children は svx の本文。 */
  let { name, voice, children }: { name: string; voice?: Voice; children: Snippet } = $props();

  let source: HTMLElement;
  let stage: HTMLElement;
  let slides: HTMLElement[] = [];
  /** スライドごとの原稿（slides と同じ並び）。button はその 1 枚だけを読むボタン。 */
  let scripts: { button: HTMLButtonElement | undefined; lines: string[] }[] = [];
  let count = $state(0);
  /** 今のスライド（0 始まり）。スクロールで一番よく見えているもの、発表中はめくったもの。 */
  let index = $state(0);
  let presenting = $state(false);
  /** 読み上げているか、今の字幕、原稿全体の長さ [s]（VOICEVOX が開いていなければ 0）、読み上げの誤り。 */
  let reading = $state(false);
  let caption = $state('');
  /** 1 枚だけ読んでいるスライド（0 始まり）。読んでいなければ -1。 */
  let solo = $state(-1);
  let total = $state(0);
  let trouble = $state('');

  /** 本文の要素を <hr> で区切り、区切りごとに section.slide に、直下の <aside>（原稿）はその下に移す。中身の無い区切りは捨てる。 */
  function split(): HTMLElement[] {
    const groups: Node[][] = [[]];
    for (const node of Array.from(source.childNodes)) {
      if (node instanceof HTMLHRElement) groups.push([]);
      else groups.at(-1)!.push(node);
    }
    const filled = groups.filter(g => g.some(n => n instanceof Element || (n.textContent ?? '').trim() !== ''));
    return filled.map((group, i) => {
      const slide = document.createElement('section');
      slide.className = 'slide';
      const body = document.createElement('div');
      body.className = 'slide-body';
      const box = group.find(n => n instanceof HTMLElement && n.tagName === 'ASIDE') as HTMLElement | undefined;
      body.append(...group.filter(n => n !== box));
      const lines = sentences(box?.textContent ?? '');
      scripts.push({ button: box && dress(box, i), lines });
      slide.append(body);
      const cover = i === 0 && body.firstElementChild?.tagName === 'H1';
      if (cover) slide.classList.add('cover');
      else {
        const foot = document.createElement('footer');
        foot.className = 'slide-foot';
        foot.textContent = `${i + 1} / ${filled.length}`;
        slide.append(foot);
      }
      stage.append(slide, ...(box ? [box] : []));
      return slide;
    });
  }

  /** 原稿の枠を整える：文章を右に寄せ、左にその 1 枚だけを読むボタンを置く。声が無ければボタンは置かない。 */
  function dress(box: HTMLElement, at: number): HTMLButtonElement | undefined {
    box.classList.add('slide-script');
    const text = document.createElement('div');
    text.append(...box.childNodes);
    box.append(text);
    if (!voice) return undefined;
    const button = document.createElement('button');
    button.type = 'button';
    button.onclick = () => void readOne(at);
    box.prepend(button);
    return button;
  }

  onMount(() => {
    slides = split();
    count = slides.length;
    void measure();
    // URL の番号のスライドへ
    const wanted = (Number(readHash().split('/')[1]) || 1) - 1;
    if (wanted > 0) slides[Math.min(wanted, count - 1)]?.scrollIntoView({ block: 'start' });
    // スクロールで一番よく見えているスライドを今のスライドにする
    /** スライドごとの見えている割合（slides と同じ並び）。 */
    const seen: number[] = [];
    const observer = new IntersectionObserver(
      entries => {
        for (const e of entries) seen[slides.indexOf(e.target as HTMLElement)] = e.intersectionRatio;
        if (presenting) return;
        let best = index;
        let ratio = 0;
        seen.forEach((r, i) => {
          if (r > ratio) [best, ratio] = [i, r];
        });
        index = best;
      },
      { threshold: [0, 0.25, 0.5, 0.75, 1] },
    );
    slides.forEach(s => observer.observe(s));
    const onFullscreen = () => {
      presenting = document.fullscreenElement === stage;
      if (!presenting) stop();
    };
    document.addEventListener('fullscreenchange', onFullscreen);
    return () => {
      stop();
      observer.disconnect();
      document.removeEventListener('fullscreenchange', onFullscreen);
    };
  });

  /** 発表中は今のスライドだけを出す。URL の番号をそろえる。 */
  $effect(() => {
    slides.forEach((s, i) => s.classList.toggle('current', i === index));
    if (count > 0) history.replaceState(history.state, '', `#${name}/${index + 1}`);
  });

  // svelte-ignore state_referenced_locally
  const reader = voice && narrator(voice);
  /** 何回目の読み上げか。止めるか読み直すと増え、古い読み上げは次の文へ進まない。 */
  let turn = 0;
  let playing: HTMLAudioElement | undefined;

  /** 秒を 分:秒 にする。 */
  const clock = (s: number) => `${Math.floor(Math.round(s) / 60)}:${String(Math.round(s) % 60).padStart(2, '0')}`;

  /** 原稿を読む長さを、スライドごとと全体で出す。VOICEVOX が開いていなければ出さない。 */
  async function measure(): Promise<void> {
    if (!reader) return;
    try {
      let sum = 0;
      for (const { button, lines } of scripts) {
        if (!button) continue;
        const seconds = await reader.seconds(lines);
        button.dataset.time = clock(seconds);
        sum += seconds + (button === scripts[0]?.button ? 0 : reader.flip);
      }
      total = sum;
    } catch {
      // 長さは目安なので、読めなければ出さない。誤りは読み上げるときに出す
    }
  }

  function stop(): void {
    turn++;
    playing?.pause();
    reading = false;
    solo = -1;
    caption = '';
  }

  /** 音を 1 つ鳴らし、鳴り終わるか止められるまで待つ。 */
  function play(url: string): Promise<void> {
    const audio = new Audio(url);
    playing = audio;
    return new Promise((resolve, reject) => {
      audio.onended = audio.onpause = () => resolve();
      audio.play().catch((e: Error) => (e.name === 'AbortError' ? resolve() : reject(e)));
    });
  }

  /** スライド 1 枚の原稿を読む。鳴らしている間に次の文（最後の文なら after）の音を作っておく。途中で止められたら false。 */
  async function readLines(lines: string[], mine: number, after?: string): Promise<boolean> {
    for (const [k, text] of lines.entries()) {
      const url = await reader!.sound(text);
      if (mine !== turn) return false;
      const next = lines[k + 1] ?? after;
      if (next) reader!.sound(next).catch(() => {});
      caption = text;
      await play(url);
      if (mine !== turn) return false;
    }
    return true;
  }

  /** 読み上げを止めて、誤りを画面に出す。 */
  function fail(e: unknown): void {
    stop();
    trouble = e instanceof Error ? e.message : String(e);
    if (presenting) void document.exitFullscreen();
  }

  /** そのスライドの原稿だけを、今の画面のまま読む。読んでいる途中なら止める。 */
  async function readOne(at: number): Promise<void> {
    const again = solo === at;
    stop();
    if (again) return;
    const mine = turn;
    trouble = '';
    solo = at;
    try {
      if (await readLines(scripts[at]!.lines, mine)) stop();
    } catch (e) {
      if (mine === turn) fail(e);
    }
  }
  $effect(() => {
    const at = solo;
    void count;
    scripts.forEach(({ button }, i) => {
      if (!button) return;
      button.textContent = i === at ? '■' : '▶';
      button.ariaLabel = i === at ? '止める' : 'このスライドの原稿を読む';
    });
  });

  /** 今のスライドの原稿を読み、終わったらめくって、最後のスライドまで続ける。 */
  async function narrate(): Promise<void> {
    if (!reader) return;
    stop();
    const mine = turn;
    trouble = '';
    reading = true;
    try {
      const start = index;
      for (let at = start; at < count; at++) {
        index = at;
        const { lines } = scripts[at]!;
        // めくったら、読む前に新しいスライドを見せる。原稿が無ければ見せるだけ
        const rest = lines.length === 0 ? SILENT : at === start ? 0 : reader.flip * 1000;
        if (rest > 0) await new Promise(done => setTimeout(done, rest));
        if (mine !== turn) return;
        if (!(await readLines(lines, mine, scripts[at + 1]?.lines[0]))) return;
        caption = '';
      }
      stop();
    } catch (e) {
      if (mine === turn) fail(e);
    }
  }

  /** めくる。読み上げていれば、めくった先から読み直す。 */
  function go(step: number): void {
    index = Math.min(Math.max(index + step, 0), count - 1);
    if (reading) void narrate();
  }
  const present = () => void stage.requestFullscreen();
  /** 読み上げを始めるか止める。始めるときは全画面にする。 */
  async function toggle(): Promise<void> {
    if (reading) return stop();
    if (!presenting) await stage.requestFullscreen();
    await narrate();
  }

  function onKey(event: KeyboardEvent): void {
    const target = event.target as HTMLElement | null;
    if (target?.closest('input, select, textarea')) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'f') present();
    else if (event.key === 'v' && reader) void toggle();
    else if (presenting && ['ArrowRight', 'PageDown', ' '].includes(event.key)) go(1);
    else if (presenting && ['ArrowLeft', 'PageUp'].includes(event.key)) go(-1);
    else return;
    event.preventDefault();
  }
</script>

<svelte:window onkeydown={onKey} />

<div class="flex flex-col gap-3">
  <div class="deck-controls flex items-center gap-3 text-sm">
    <span class="font-mono text-subtle">{count} 枚</span>
    <button type="button" onclick={present}>発表（F）</button>
    {#if reader}
      <button type="button" onclick={toggle}>読み上げ（V）</button>
      {#if total > 0}<span class="font-mono text-subtle">原稿 {clock(total)}</span>{/if}
    {/if}
    {#if trouble}<span class="note" aria-live="polite">{trouble}</span>{/if}
  </div>
  <div class={['deck-stage', { reading }]} bind:this={stage} style:--deck-ink={PALETTE.ink} style:--deck-accent={BEAMER_STRUCTURE}
    style:--deck-alert={BEAMER_ALERT}>
    {#if reading}<p class="caption">{caption}</p>{/if}
  </div>
</div>
<!-- 本文はいったんここに組み、onMount で section.slide に移す -->
<div hidden bind:this={source}>{@render children()}</div>

<style>
  .deck-stage {
    display: flex;
    flex-direction: column;
    gap: 1.5rem;
  }
  .deck-stage :global(section.slide) {
    position: relative;
    container-type: inline-size;
    aspect-ratio: 16 / 9;
    width: 100%;
    overflow: hidden;
    background: white;
    box-shadow: 0 1px 4px rgb(0 0 0 / 0.12);
    color: var(--deck-ink);
    scroll-margin-top: 1rem;
  }
  .deck-stage :global(.slide-body) {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    gap: 1.8cqw;
    padding: 3.5cqw 5cqw 5cqw;
    font-size: 2.4cqw;
    line-height: 1.5;
  }
  .deck-stage :global(.slide-body > :is(p, ul, ol, table, .katex-display)) {
    margin: 0;
  }
  .deck-stage :global(.slide-body > h2) {
    margin: 0 0 1cqw;
    font-size: 3.4cqw;
    font-weight: 400;
    color: var(--deck-accent);
  }
  .deck-stage :global(.slide-body h3) {
    margin: 0;
    font-size: 2.5cqw;
    font-weight: 400;
    color: var(--deck-accent);
  }
  .deck-stage :global(.slide-body strong) {
    font-weight: inherit;
    color: var(--deck-alert);
  }
  .deck-stage :global(.slide-body :is(ul, ol)) {
    display: flex;
    flex-direction: column;
    gap: 0.8cqw;
    padding-left: 3cqw;
  }
  .deck-stage :global(.slide-body ul) {
    list-style: none;
  }
  .deck-stage :global(.slide-body ul > li) {
    position: relative;
  }
  .deck-stage :global(.slide-body ul > li::before) {
    content: '▶';
    position: absolute;
    left: -2.6cqw;
    top: 0.35em;
    font-size: 0.7em;
    color: var(--deck-accent);
  }
  .deck-stage :global(.slide-body ol) {
    list-style: decimal;
  }
  .deck-stage :global(.slide-body li :is(ul, ol)) {
    margin-top: 0.6cqw;
    font-size: 0.9em;
  }
  /* 表は booktabs の罫線（上下と見出しの下） */
  .deck-stage :global(.slide-body table) {
    border-collapse: collapse;
    border-top: 0.15cqw solid var(--deck-ink);
    border-bottom: 0.15cqw solid var(--deck-ink);
  }
  .deck-stage :global(.slide-body thead th) {
    border-bottom: 0.08cqw solid var(--deck-ink);
    font-weight: 400;
  }
  .deck-stage :global(.slide-body :is(th, td)) {
    padding: 0.3cqw 1.2cqw;
    text-align: left;
  }
  .deck-stage :global(.slide-body .katex-display) {
    font-size: 1em;
  }
  .deck-stage :global(.slide-body .cols) {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4cqw;
    align-items: start;
  }
  .deck-stage :global(.slide-body section.card) {
    margin: 0;
    border: 0;
    box-shadow: none;
    background: transparent;
    padding: 0;
  }
  /* 表紙：題、名前、日付を中央に */
  .deck-stage :global(section.slide.cover .slide-body) {
    justify-content: center;
    align-items: center;
    text-align: center;
    gap: 3cqw;
  }
  .deck-stage :global(section.slide.cover h1) {
    margin: 0;
    font-size: 4cqw;
    font-weight: 400;
    line-height: 1.4;
    color: var(--deck-accent);
  }
  .deck-stage :global(section.slide.cover h1 ~ p) {
    margin: 0;
  }
  /* 右下の番号 */
  .deck-stage :global(.slide-foot) {
    position: absolute;
    right: 1.5cqw;
    bottom: 1cqw;
    font-size: 1.8cqw;
    font-variant-numeric: tabular-nums;
  }
  /* 原稿：スライドの下に。左にその 1 枚を読むボタンと、読む長さ */
  .deck-stage :global(.slide-script) {
    display: flex;
    align-items: flex-start;
    gap: 1rem;
    padding: 0 1rem 1rem;
    line-height: 1.8;
  }
  .deck-stage :global(.slide-script > button) {
    flex: none;
    font-size: 0.8em;
    font-variant-numeric: tabular-nums;
  }
  .deck-stage :global(.slide-script > button[data-time])::after {
    content: ' ' attr(data-time);
  }
  .deck-stage:fullscreen :global(.slide-script),
  .deck-stage:not(:fullscreen) .caption {
    display: none;
  }
  /* 発表：今のスライドだけを画面いっぱいに */
  .deck-stage:fullscreen {
    justify-content: center;
    align-items: center;
    background: #111;
  }
  .deck-stage:fullscreen :global(section.slide) {
    display: none;
    width: min(100vw, 177.78vh);
    box-shadow: none;
  }
  .deck-stage:fullscreen :global(section.slide.current) {
    display: block;
  }
  /* 読み上げ：スライドを字幕の分だけ縮め、字幕を重ねずに下に置く */
  .deck-stage.reading:fullscreen {
    --caption: 14vh;
    gap: 0;
  }
  .deck-stage.reading:fullscreen :global(section.slide) {
    width: min(100vw, calc((100vh - var(--caption)) * 16 / 9));
  }
  .caption {
    order: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    height: var(--caption);
    margin: 0;
    padding: 0 4vw;
    color: white;
    font-size: 3.4vh;
    line-height: 1.5;
    text-align: center;
  }
</style>
