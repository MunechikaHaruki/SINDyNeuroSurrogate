<!--
  スライドの枠。svx の report のうち frontmatter に slides: true を持つものを、本文の --- （mdsvex が <hr> にする）で区切り、16:9 のスライドを縦に並べて見せる。
  見た目は beamer の既定のテーマに寄せる（構造の色は beamer の structure の青、箇条書きは青い三角）。
  1 枚目が # の題で始まれば表紙（中央寄せ）にする。本文のスライドは ## を左上の見出しにし、右下に番号を置く（表紙には置かない）。飾りは置かない。<div class="cols"> で 2 段組み、<strong> は beamer の alert の赤。
  F で全画面の発表になり、← → でめくる。URL の #<名前>/<番号>（1 始まり）で何枚目かを指す。PDF は reports/slide/export.ts がスライドを 1 枚ずつ撮って綴じる。
  原稿は、スライドごとに <aside> の中に書く（前後に空行）。スライドには出さず、すぐ下の欄（./script.svelte）に並べ、置いた画面に口があればそこで直せて、手を止めると svx に書き戻す（../app/scripts.svelte.ts）。欄のボタンはその 1 枚だけを、全画面にせずに読む。
  話すときの要点は、原稿とは別の <aside class="points"> に箇条書きで書く（1 枚に 3 つまで、語句だけ。../../reports/slide/script.test.ts が確かめる）。スライドにも原稿の欄にも出さず、読み上げもせず、発表中に iPad へ渡すだけ。
  発表している間は、今の位置を計算する機械の API の口 talk へ送り続け（全部の原稿は変わったときだけ）、iPad の発表者の画面（remote/talk/pad.html）で押された「次へ・前へ」とシークバーで選んだスライドへめくる。iPad は原稿と話す予定の長さを手元に持つので、途中で中継が落ちても原稿は消えない。
  V で全画面にして、frontmatter の voice の声（VOICEVOX。../app/voice.ts、設定の欄は ./voice.svelte）が今のスライドから原稿を読み、字幕を出し、読み終えたらめくる。読んでいる間は ← → が 1 文ずつ前後へ移り（スライドもまたぐ）、空白で一時停止と再開（止めた文の頭から）、PageUp・PageDown がめくる。E か字幕のクリックで止めて今の文を字幕の場所で直し、Enter で書き戻してその文から読み直す（Shift+Enter は改行、Tab は直さずに戻る）。
  区切りの前には空行を置く（--- の直前が文の行だと、Markdown は見出しにしてしまう）。
-->
<script lang="ts">
  import { onMount, type Snippet } from 'svelte';
  import type { Attachment } from 'svelte/attachments';
  import type { TalkDeck, TalkSlide } from '../../../shared/api/talk.ts';
  import { call } from '../app/api.ts';
  import { Scripts } from '../app/scripts.svelte.ts';
  import { narrator, sentences, type Sentence, type Voice } from '../app/voice.ts';
  import { PALETTE } from './palette.ts';
  import ScriptRow from './script.svelte';
  import VoicePanel from './voice.svelte';

  /** beamer の既定のテーマの structure の色（rgb 0.2, 0.2, 0.7）と alert の色（red）。 */
  const BEAMER_STRUCTURE = 'rgb(51 51 179)';
  const BEAMER_ALERT = 'rgb(255 0 0)';

  /** 原稿の無いスライドを、読み上げの途中で見せておく時間 [ms]。 */
  const SILENT = 2000;
  /** 原稿か声を変える手が止まってから、読む長さを測り直すまで [ms]。 */
  const MEASURE_AFTER = 400;
  /** 発表している間に、今のスライドを iPad へ送り、押されたものを受け取る間隔 [ms]。 */
  const TALK_EVERY = 700;
  /** 読み上げで長さを測れないときの、原稿 1 字あたりの話す長さの見積もり [s]（今の声と速さで測った値に合わせた）。 */
  const SECONDS_PER_CHAR = 0.14;

  /** name は report の名前（URL の # の頭）、voice は原稿を読み上げる声（無ければ読み上げない）、children は svx の本文。 */
  let { name, voice, children }: { name: string; voice?: Voice; children: Snippet } = $props();

  let source: HTMLElement;
  let stage: HTMLElement;
  let slides: HTMLElement[] = [];
  /** スライドごとの要点（iPad へ渡すだけで、この画面には出さない）。 */
  let points: string[][] = [];
  // svelte-ignore state_referenced_locally
  const scripts = new Scripts(name, voice);
  let count = $state(0);
  /** 今のスライド（0 始まり）。スクロールで一番よく見えているもの、発表中はめくったもの。 */
  let index = $state(0);
  let presenting = $state(false);
  /** 全画面で通しで読んでいるか。 */
  let reading = $state(false);
  /** 1 枚だけ読んでいるスライド（0 始まり）。読んでいなければ -1。 */
  let solo = $state(-1);
  /** 今読んでいる文。at 枚目の line 文目（0 始まり）。 */
  let now = $state.raw<{ at: number; line: number; text: string } | null>(null);
  /** スライドごとの読む長さ [s]。VOICEVOX が開いていなければ空。 */
  let seconds = $state.raw<number[]>([]);
  let trouble = $state('');
  /** 読み上げを止めて直している文。at 枚目の line 文目で、原稿の start から end の字を draft に置き換える。 */
  /** 読み上げを空白で止めているか。今の文の頭から読み直して続ける。 */
  let paused = $state(false);
  let editing = $state<{ at: number; line: number; start: number; end: number; draft: string } | null>(null);

  /** 要素の見えている字（KaTeX の読み上げ用の MathML を除く）。 */
  function visibleText(element: Element): string {
    const copy = element.cloneNode(true) as HTMLElement;
    copy.querySelectorAll('.katex-mathml').forEach(node => node.remove());
    return (copy.textContent ?? '').replace(/​/g, '').trim();
  }

  /** 本文の要素を <hr> で区切り、区切りごとに section.slide に移す。直下の <aside>（原稿）と <aside class="points">（要点）は抜いて、原稿の文字と要点の並びを返す。中身の無い区切りは捨てる。 */
  function split(): { slides: HTMLElement[]; texts: string[]; points: string[][] } {
    const groups: Node[][] = [[]];
    for (const node of Array.from(source.childNodes)) {
      if (node instanceof HTMLHRElement) groups.push([]);
      else groups.at(-1)!.push(node);
    }
    const filled = groups.filter(g => g.some(n => n instanceof Element || (n.textContent ?? '').trim() !== ''));
    const texts: string[] = [];
    const points: string[][] = [];
    const made = filled.map((group, i) => {
      const slide = document.createElement('section');
      slide.className = 'slide';
      const body = document.createElement('div');
      body.className = 'slide-body';
      const asides = group.filter((n): n is HTMLElement => n instanceof HTMLElement && n.tagName === 'ASIDE');
      const listed = asides.find(n => n.classList.contains('points'));
      const aside = asides.find(n => n !== listed);
      body.append(...group.filter(n => !asides.includes(n as HTMLElement)));
      texts.push((aside?.textContent ?? '').trim());
      points.push(listed ? Array.from(listed.querySelectorAll('li'), visibleText) : []);
      slide.append(body);
      const cover = i === 0 && body.firstElementChild?.tagName === 'H1';
      if (cover) slide.classList.add('cover');
      else {
        const foot = document.createElement('footer');
        foot.className = 'slide-foot';
        foot.textContent = `${i + 1} / ${filled.length}`;
        slide.append(foot);
      }
      // 原稿の欄（奇数の order）と交互に並べる
      slide.style.order = String(2 * i);
      stage.append(slide);
      return slide;
    });
    return { slides: made, texts, points };
  }

  onMount(() => {
    const made = split();
    slides = made.slides;
    points = made.points;
    count = slides.length;
    void scripts.start(made.texts);
    // URL の番号のスライドへ。描き直し（svx を直したとき）では、組み直す間に縮んだページのまま下の方に残らないよう、1 枚目でも合わせる
    const wanted = Math.min((Number(decodeURIComponent(location.hash.slice(1)).split('/')[1]) || 1) - 1, count - 1);
    index = wanted;
    slides[wanted]?.scrollIntoView({ block: 'start' });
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
    // 閉じるか描き直す前に、書きかけの原稿を送る
    const onLeave = () => scripts.flush(true);
    window.addEventListener('pagehide', onLeave);
    return () => {
      onLeave();
      window.removeEventListener('pagehide', onLeave);
      stop();
      observer.disconnect();
      document.removeEventListener('fullscreenchange', onFullscreen);
    };
  });

  /** 発表中は今のスライドだけを出す。URL の番号をそろえる。スクロールのたびに変わるので、# を見ている画面を動かさないよう URL だけを書き換え、描き直したときは location.hash を直に読む。 */
  $effect(() => {
    slides.forEach((s, i) => s.classList.toggle('current', i === index));
    if (count > 0) history.replaceState(history.state, '', `#${name}/${index + 1}`);
  });

  const reader = $derived(scripts.voice && narrator(scripts.voice));
  /** 何回目の読み上げか。止めるか読み直すと増え、古い読み上げは次の文へ進まない。 */
  let turn = 0;
  /** 音の出口。文ごとに開け閉めすると閉じるときに文末が落ちるので、1 つを開いたまま使う。 */
  let output: AudioContext | undefined;
  /** 今鳴らしている文の音と、止められたときに待ちを解く口。 */
  let playing: { source: AudioBufferSourceNode; done: () => void } | undefined;

  /** 秒を 分:秒 にする。 */
  const clock = (s: number) => `${Math.floor(Math.round(s) / 60)}:${String(Math.round(s) % 60).padStart(2, '0')}`;

  /** 原稿を読む長さを、スライドごとに測る。読めなければ出さない（誤りは読み上げるときに出す）。 */
  $effect(() => {
    const measurer = reader;
    const texts = scripts.texts.map(text => sentences(text).map(s => s.text));
    // 読み始めたら測り直す（後から VOICEVOX を開いたとき）
    void (now === null);
    if (!measurer) return;
    let alive = true;
    const timer = setTimeout(async () => {
      try {
        const measured: number[] = [];
        for (const lines of texts) measured.push(alive ? await measurer.seconds(lines) : 0);
        if (alive) seconds = measured;
      } catch {
        if (alive) seconds = [];
      }
    }, MEASURE_AFTER);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  });
  /** 通しで読む長さ [s]。原稿のあるスライドだけを、めくる間も入れて足す。 */
  const total = $derived(seconds.reduce((sum, s, at) => sum + (s > 0 ? s + (at > 0 ? (reader?.flip ?? 0) : 0) : 0), 0));

  /** 鳴らしている音を止め、古い読み上げが先へ進まないようにする。画面は読み上げのまま。 */
  function halt(): void {
    turn++;
    if (playing) {
      playing.source.onended = null;
      playing.source.stop();
      playing.done();
      playing = undefined;
    }
  }

  function stop(): void {
    halt();
    editing = null;
    paused = false;
    reading = false;
    solo = -1;
    now = null;
  }

  /** 音を 1 つ鳴らし、鳴り終わるか止められるまで待つ。 */
  async function play(url: string): Promise<void> {
    output ??= new AudioContext();
    if (output.state === 'suspended') await output.resume();
    const buffer = await output.decodeAudioData(await (await fetch(url)).arrayBuffer());
    const source = output.createBufferSource();
    source.buffer = buffer;
    source.connect(output.destination);
    return new Promise(resolve => {
      const done = () => resolve();
      playing = { source, done };
      source.onended = () => {
        if (playing?.source === source) playing = undefined;
        resolve();
      };
      source.start();
    });
  }

  /** at 枚目の今の原稿。 */
  const linesOf = (at: number): Sentence[] => sentences(scripts.texts[at] ?? '');

  /** at 枚目の原稿を、from 文目から読む。鳴らしている間に次の音を作っておく（follow なら次のスライドの頭も）。途中で止められたら false。 */
  async function readSlide(at: number, from: number, mine: number, follow: boolean): Promise<boolean> {
    const lines = linesOf(at);
    for (let line = from; line < lines.length; line++) {
      const voiced = reader!;
      const { text } = lines[line]!;
      const url = await voiced.sound(text);
      if (mine !== turn) return false;
      const next = lines[line + 1] ?? (follow ? linesOf(at + 1)[0] : undefined);
      if (next) voiced.sound(next.text).catch(() => {});
      now = { at, line, text };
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

  /** at 枚目の原稿だけを、from 文目から、今の画面のまま読む。 */
  async function readOne(at: number, from: number): Promise<void> {
    stop();
    const mine = turn;
    trouble = '';
    solo = at;
    try {
      if (await readSlide(at, from, mine, false)) stop();
    } catch (e) {
      if (mine === turn) fail(e);
    }
  }

  /** start 枚目の原稿を from 文目から読み、終わったらめくって、最後のスライドまで続ける。 */
  async function narrate(start = index, from = 0): Promise<void> {
    if (!reader) return;
    stop();
    const mine = turn;
    trouble = '';
    reading = true;
    try {
      for (let at = start; at < count; at++) {
        index = at;
        now = null;
        // めくったら、読む前に新しいスライドを見せる。原稿が無ければ見せるだけ
        const rest = linesOf(at).length === 0 ? SILENT : at === start ? 0 : reader.flip * 1000;
        if (rest > 0) await new Promise(done => setTimeout(done, rest));
        if (mine !== turn) return;
        if (!(await readSlide(at, at === start ? from : 0, mine, true))) return;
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
  /** 読み上げ中に、文を 1 つ前（-1）か次（1）へ移って読み直す。スライドの端を越えたら、原稿のある隣のスライドへ。両端では動かない。 */
  function skip(step: 1 | -1): void {
    let at = now?.at ?? index;
    let line = (now?.line ?? (step > 0 ? -1 : 0)) + step;
    while (line < 0 || line >= linesOf(at).length) {
      at += step;
      if (at < 0 || at >= count) return;
      line = step > 0 ? 0 : linesOf(at).length - 1;
    }
    void narrate(at, line);
  }
  /** 読み上げを一時停止するか、止めた文の頭から続ける。 */
  function pause(): void {
    if (paused) void narrate(now?.at ?? index, now?.line ?? 0);
    else {
      halt();
      paused = true;
    }
  }
  /** 読み上げを止めて、今の文を字幕の場所で直す。 */
  function beginEdit(): void {
    if (!reading || !now || !scripts.editable) return;
    const sentence = linesOf(now.at)[now.line];
    if (!sentence) return;
    halt();
    const text = scripts.texts[now.at]!;
    editing = { at: now.at, line: now.line, start: sentence.start, end: sentence.end, draft: text.slice(sentence.start, sentence.end) };
  }
  /** 直した文を原稿に入れて書き戻し、その文から読み直す。 */
  function commitEdit(): void {
    if (!editing) return;
    const { at, line, start, end, draft } = editing;
    const text = scripts.texts[at]!;
    scripts.edit(at, text.slice(0, start) + draft.trim() + text.slice(end));
    scripts.flush();
    editing = null;
    void narrate(at, line);
  }
  /** 直すのをやめて、その文から読み直す。 */
  function cancelEdit(): void {
    if (!editing) return;
    const { at, line } = editing;
    editing = null;
    void narrate(at, line);
  }
  /** 開いた欄にすぐ打てるようにする。 */
  const focus: Attachment<HTMLTextAreaElement> = node => node.focus();
  const present = () => void stage.requestFullscreen();
  /** 番号の欄で n 枚目（1 始まり）へ飛ぶ。範囲の外は端に寄せる。 */
  function jump(n: number): void {
    if (!Number.isFinite(n) || count === 0) return;
    const to = Math.min(Math.max(Math.round(n), 1), count) - 1;
    index = to;
    slides[to]?.scrollIntoView({ block: 'start' });
  }
  /** 発表を始めた時刻 [ms]。iPad の画面の時計の起点。 */
  let started = 0;
  /** at 枚目の見出しの文字。数式は見えている字だけを取る（KaTeX の読み上げ用の MathML を除く）。 */
  function titleOf(at: number): string {
    const heading = slides[at]?.querySelector('h1, h2');
    return heading ? visibleText(heading) : '';
  }
  /** 文字列の短い印（FNV-1a）。原稿が変わったかを中継と iPad が見分けるのに使う。 */
  function mark(text: string): string {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
    return (h >>> 0).toString(16);
  }
  /** iPad へ渡す、全部のスライドの見出しと原稿の文と要点と、話す予定の長さ（測った読む長さ、無ければ字数からの見積もりに、めくる間を足したもの。原稿が無ければ SILENT）。 */
  function talkDeck(): TalkDeck {
    const titles = slides.map((_, at) => titleOf(at));
    const lines = slides.map((_, at) => linesOf(at).map(s => s.text));
    const planned = lines.map((texts, at) => {
      if (texts.length === 0) return SILENT / 1000;
      const spoken = seconds[at] || texts.join('').length * SECONDS_PER_CHAR;
      return Math.round(spoken + (at > 0 ? (reader?.flip ?? 0) : 0));
    });
    return { version: mark(JSON.stringify([titles, lines, points, planned])), titles, lines, points, seconds: planned };
  }
  /** at 枚目（0 始まり）へ飛ぶ。読み上げていれば、そこから読み直す。 */
  function goTo(at: number): void {
    index = Math.min(Math.max(Math.round(at), 0), count - 1);
    if (reading) void narrate();
  }
  /** 発表している間、今の位置を送り続け、iPad で押された「次へ・前へ」でめくる。原稿は、中継の持つ印が違うときだけ添える。届かなくても発表は止めない。 */
  $effect(() => {
    if (!presenting) return;
    started = Date.now();
    /** 中継が持っている原稿の印（分からなければ null）。 */
    let held: string | null = null;
    let busy = false;
    const timer = setInterval(async () => {
      if (busy) return;
      busy = true;
      try {
        const deck = talkDeck();
        const slide: TalkSlide = { at: index, line: reading && now?.at === index ? now.line : null, started };
        const reply = await call('talk', { from: 'deck', slide, version: deck.version, ...(held === deck.version ? {} : { deck }) });
        held = reply.version;
        for (const command of reply.commands) {
          if (command === 'next') go(1);
          else if (command === 'prev') go(-1);
          else goTo(command);
        }
      } catch {
        // iPad の中継に届かなくても、Mac の発表はそのまま続ける
        held = null;
      } finally {
        busy = false;
      }
    }, TALK_EVERY);
    return () => clearInterval(timer);
  });

  /** 読み上げを始めるか止める。始めるときは全画面にする。 */
  async function toggle(): Promise<void> {
    if (reading) return stop();
    if (!presenting) await stage.requestFullscreen();
    await narrate();
  }

  function onKey(event: KeyboardEvent): void {
    const target = event.target as HTMLElement | null;
    if (editing || (target?.closest('input, select, textarea') && !presenting)) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'Escape' && solo >= 0) stop();
    else if (event.key === 'f') present();
    else if (event.key === 'v' && reader) void toggle();
    else if (reading && event.key === ' ') pause();
    else if (reading && event.key === 'e') beginEdit();
    else if (reading && event.key === 'ArrowRight') skip(1);
    else if (reading && event.key === 'ArrowLeft') skip(-1);
    else if (presenting && ['ArrowRight', 'PageDown', ' '].includes(event.key)) go(1);
    else if (presenting && ['ArrowLeft', 'PageUp'].includes(event.key)) go(-1);
    else return;
    event.preventDefault();
  }
</script>

<svelte:window onkeydown={onKey} />

<div class="flex flex-col gap-3">
  <div class="deck-controls flex flex-wrap items-center gap-x-3 gap-y-2 bg-paper text-sm">
    <button type="button" onclick={present}>発表（F）</button>
    <label class="inline-flex items-center gap-1">
      <input
        type="number"
        min="1"
        max={count}
        value={index + 1}
        class="w-14 text-right"
        aria-label="何枚目へ飛ぶか"
        onkeydown={event => {
          if (event.key === 'Enter') jump(Number(event.currentTarget.value));
        }}
        onchange={event => jump(Number(event.currentTarget.value))}
      />
      / {count}
    </label>
    {#if reader}
      <button type="button" onclick={toggle}>読み上げ（V）</button>
      {#if total > 0}<span class="font-mono text-subtle">原稿 {clock(total)}</span>{/if}
    {/if}
    {#if scripts.voice}<VoicePanel voice={scripts.voice} editable={scripts.editable} ontune={patch => scripts.tune(patch)} />{/if}
    {#if scripts.editable}<span class="ml-auto text-subtle">{scripts.status === '同じ' ? '保存済み' : scripts.status}</span>{/if}
    {#if trouble || scripts.trouble}<p class="w-full text-rust" role="alert">{trouble || scripts.trouble}</p>{/if}
  </div>
  <div class={['deck-stage', { reading }]} bind:this={stage} style:--deck-ink={PALETTE.ink} style:--deck-accent={BEAMER_STRUCTURE} style:--deck-alert={BEAMER_ALERT}>
    {#each scripts.texts as text, at (at)}
      {#if scripts.editable || text}
        <ScriptRow {at} {text} seconds={seconds[at] ? clock(seconds[at]) : undefined} now={now?.at === at ? now.line : -1} playing={solo === at} editable={scripts.editable} speaks={reader !== undefined} onedit={next => scripts.edit(at, next)} onleave={() => scripts.flush()} onread={from => void readOne(at, from)} onstop={stop} />
      {/if}
    {/each}
    {#if reading && editing}
      <textarea
        class="caption caption-edit"
        aria-label="今の文を直す"
        bind:value={editing.draft}
        {@attach focus}
        onkeydown={event => {
          // 変換中の Enter は確定なので拾わない。Shift+Enter は改行
          if (event.isComposing) return;
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            commitEdit();
          } else if (event.key === 'Tab') {
            event.preventDefault();
            cancelEdit();
          }
        }}></textarea>
    {:else if reading}
      <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
      <p class={['caption', { paused }]} onclick={beginEdit}>{now?.text ?? ''}</p>
    {/if}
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
    scroll-margin-top: 4rem;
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
  /* 操作の列は、どのスライドを見ていても手が届くよう上に留める */
  .deck-controls {
    position: sticky;
    top: 0;
    z-index: 10;
    padding: 0.5rem 0;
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
    order: 9999;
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
  /* 一時停止中は字幕を薄くする */
  .caption.paused {
    opacity: 0.5;
  }
  /* 読み上げ中に直す文。字幕と同じ場所と大きさで、打てることが分かるよう枠を付ける */
  .caption-edit {
    box-sizing: border-box;
    width: 100%;
    padding: 1vh 4vw;
    border: 1px solid #888;
    background: #222;
    font-family: inherit;
    resize: none;
  }
</style>
