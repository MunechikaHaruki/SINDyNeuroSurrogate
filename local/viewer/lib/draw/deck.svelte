<!--
  スライドの枠。svx の report のうち frontmatter に slides: true を持つものを、本文の --- （mdsvex が <hr> にする）で区切り、16:9 のスライドを縦に並べて見せる。
  見た目は beamer の既定のテーマに寄せる（構造の色は beamer の structure の青、箇条書きは青い三角）。
  1 枚目が # の題で始まれば表紙（中央寄せ）にする。本文のスライドは ## を左上の見出しにし、右下に番号を置く。飾りは置かない。<div class="cols"> で 2 段組み、<strong> は beamer の alert の赤。
  F で全画面の発表になり、← → でめくる。URL の #<名前>/<番号>（1 始まり）で何枚目かを指す。印刷では 1 枚 1 ページ（PDF はブラウザの印刷から）。
  区切りの前には空行を置く（--- の直前が文の行だと、Markdown は見出しにしてしまう）。
-->
<script lang="ts">
  import { onMount, type Snippet } from 'svelte';
  import { hash as readHash } from '../app/hash.svelte.ts';
  import { PALETTE } from './palette.ts';

  /** beamer の既定のテーマの structure の色（rgb 0.2, 0.2, 0.7）と alert の色（red）。 */
  const BEAMER_STRUCTURE = 'rgb(51 51 179)';
  const BEAMER_ALERT = 'rgb(255 0 0)';

  /** name は report の名前（URL の # の頭）、children は svx の本文。 */
  let { name, children }: { name: string; children: Snippet } = $props();

  let source: HTMLElement;
  let stage: HTMLElement;
  let slides: HTMLElement[] = [];
  let count = $state(0);
  /** 今のスライド（0 始まり）。スクロールで一番よく見えているもの、発表中はめくったもの。 */
  let index = $state(0);
  let presenting = $state(false);

  /** 本文の要素を <hr> で区切り、区切りごとに section.slide に移す。中身の無い区切りは捨てる。 */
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
      body.append(...group);
      slide.append(body);
      if (i === 0 && body.firstElementChild?.tagName === 'H1') slide.classList.add('cover');
      const foot = document.createElement('footer');
      foot.className = 'slide-foot';
      foot.textContent = `${i + 1} / ${filled.length}`;
      slide.append(foot);
      stage.append(slide);
      return slide;
    });
  }

  onMount(() => {
    slides = split();
    count = slides.length;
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
    // 印刷のあいだだけ、スライドまでの祖先に印を付け、ほかを組版から外す（白紙のページを出さない）
    const beforePrint = () => {
      document.documentElement.classList.add('deck-printing');
      for (let e = stage.parentElement; e && e !== document.body; e = e.parentElement) e.setAttribute('data-deck-path', '');
    };
    const afterPrint = () => {
      document.documentElement.classList.remove('deck-printing');
      for (const e of document.querySelectorAll('[data-deck-path]')) e.removeAttribute('data-deck-path');
    };
    window.addEventListener('beforeprint', beforePrint);
    window.addEventListener('afterprint', afterPrint);
    const onFullscreen = () => (presenting = document.fullscreenElement === stage);
    document.addEventListener('fullscreenchange', onFullscreen);
    return () => {
      observer.disconnect();
      document.removeEventListener('fullscreenchange', onFullscreen);
      window.removeEventListener('beforeprint', beforePrint);
      window.removeEventListener('afterprint', afterPrint);
      afterPrint();
    };
  });

  /** 発表中は今のスライドだけを出す。URL の番号をそろえる。 */
  $effect(() => {
    slides.forEach((s, i) => s.classList.toggle('current', i === index));
    if (count > 0) history.replaceState(history.state, '', `#${name}/${index + 1}`);
  });

  const go = (step: number) => (index = Math.min(Math.max(index + step, 0), count - 1));
  const present = () => void stage.requestFullscreen();

  function onKey(event: KeyboardEvent): void {
    const target = event.target as HTMLElement | null;
    if (target?.closest('input, select, textarea')) return;
    if (event.key === 'f') present();
    else if (presenting && ['ArrowRight', 'PageDown', ' '].includes(event.key)) go(1);
    else if (presenting && ['ArrowLeft', 'PageUp'].includes(event.key)) go(-1);
    else return;
    event.preventDefault();
  }
</script>

<svelte:window onkeydown={onKey} />
<svelte:head>
  {@html `<style>
    @media print {
      @page { size: 254mm 142.875mm; margin: 0; }
      html { scrollbar-gutter: auto !important; }
      html, body { background: white !important; margin: 0 !important; padding: 0 !important; }
      html.deck-printing body *:not([data-deck-path]):not(.deck-stage):not(.deck-stage *) { display: none !important; }
      html.deck-printing [data-deck-path] { display: block !important; position: static !important; margin: 0 !important; padding: 0 !important; border: 0 !important; box-shadow: none !important; background: none !important; width: auto !important; max-width: none !important; min-height: 0 !important; height: auto !important; overflow: visible !important; }
      html.deck-printing .deck-stage { display: block !important; }
      html.deck-printing .deck-stage > section.slide { display: block !important; width: 254mm !important; height: 142.875mm !important; aspect-ratio: auto !important; box-shadow: none !important; break-after: page; break-inside: avoid; }
      html.deck-printing .deck-stage > section.slide:last-child { break-after: auto; }
    }
  </style>`}
</svelte:head>

<div class="flex flex-col gap-3">
  <div class="deck-controls flex items-center gap-3 text-sm">
    <span class="font-mono text-subtle">{count} 枚</span>
    <button type="button" onclick={present}>発表（F）</button>
    <button type="button" onclick={() => print()}>PDF（印刷）</button>
  </div>
  <div class="deck-stage" bind:this={stage} style:--deck-ink={PALETTE.ink} style:--deck-accent={BEAMER_STRUCTURE}
    style:--deck-alert={BEAMER_ALERT}></div>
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
    font-size: 1.2cqw;
    font-variant-numeric: tabular-nums;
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
</style>
