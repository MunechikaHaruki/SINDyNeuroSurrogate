<!--
  スライド 1 枚の原稿の欄。左のボタンでその 1 枚を読み、右で原稿を直す。読んでいる文には色を敷く。
  ⌘Enter（Ctrl+Enter）はカーソルのある文から読み、読んでいる間は止める。Esc も止める。
  textarea の中には色を敷けないので、同じ文字組の写し（.mirror）を後ろに重ね、高さも写しに合わせる。
-->
<script lang="ts">
  import { sentences } from '../app/voice.ts';

  /** at は何枚目か（0 始まり）、seconds は読む長さ（分からなければ無し）、now は読んでいる文の番号（読んでいなければ -1）、playing はこの 1 枚を読む途中か、speaks は声があるか。onread は何文目から読むか。 */
  let {
    at, text, seconds, now, playing, editable, speaks, onedit, onleave, onread, onstop,
  }: {
    at: number; text: string; seconds: string | undefined; now: number; playing: boolean; editable: boolean; speaks: boolean;
    onedit: (text: string) => void; onleave: () => void; onread: (from: number) => void; onstop: () => void;
  } = $props();

  const lines = $derived(sentences(text));
  const lit = $derived(lines[now]);

  function onkeydown(event: KeyboardEvent & { currentTarget: HTMLTextAreaElement }): void {
    if (event.isComposing) return;
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      if (playing) return onstop();
      const cursor = event.currentTarget.selectionStart;
      const from = lines.findIndex(line => cursor <= line.end);
      onread(from < 0 ? Math.max(lines.length - 1, 0) : from);
    } else if (event.key === 'Escape' && playing) onstop();
  }
</script>

<div class="slide-script" style:order={2 * at + 1}>
  {#if speaks}
    <!-- 押してもカーソルを原稿に残す -->
    <button type="button" disabled={lines.length === 0} aria-label={playing ? '止める' : `${at + 1} 枚目の原稿を読む`}
      onmousedown={e => e.preventDefault()} onclick={() => (playing ? onstop() : onread(0))}>
      <span>{playing ? '■' : '▶'}</span><span>{lines.length > 0 && seconds ? seconds : '–:––'}</span>
    </button>
  {/if}
  <div class="paper">
    <div class="mirror" aria-hidden="true">{#if lit}{text.slice(0, lit.start)}<mark>{text.slice(lit.start, lit.end)}</mark>{text.slice(lit.end)}{:else}{text}{/if}&#8203;</div>
    <textarea value={text} readonly={!editable} spellcheck="false" aria-label={`${at + 1} 枚目の原稿`} placeholder={editable ? '原稿' : ''}
      oninput={e => onedit(e.currentTarget.value)} onblur={onleave} {onkeydown}></textarea>
  </div>
</div>

<style>
  .slide-script {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 1rem;
  }
  button {
    display: flex;
    flex: none;
    align-self: flex-start;
    justify-content: space-between;
    gap: 0.5rem;
    width: 5.5rem;
    font-size: 0.85rem;
    font-variant-numeric: tabular-nums;
  }
  button:disabled {
    opacity: 0.4;
  }
  .paper {
    position: relative;
    flex: 1;
    min-width: 0;
  }
  /* 写しと textarea は、文字の位置が 1 px もずれないよう同じ組み方にする */
  .mirror,
  textarea {
    box-sizing: border-box;
    width: 100%;
    margin: 0;
    padding: 0.3rem 0.75rem;
    border: 1px solid transparent;
    border-radius: 0.5rem;
    font: inherit;
    font-size: 1rem;
    line-height: 1.8;
    letter-spacing: normal;
    white-space: pre-wrap;
    overflow-wrap: break-word;
  }
  .mirror {
    min-height: calc(1.8rem + 0.6rem + 2px);
    color: transparent;
  }
  .mirror mark {
    border-radius: 0.2rem;
    background: rgb(51 51 179 / 0.16);
    color: transparent;
  }
  textarea {
    position: absolute;
    inset: 0;
    height: 100%;
    overflow: hidden;
    resize: none;
    background: transparent;
    color: inherit;
  }
  textarea:not(:read-only):hover {
    border-color: rgb(0 0 0 / 0.12);
  }
  textarea:not(:read-only):focus {
    border-color: rgb(51 51 179 / 0.5);
    outline: none;
  }
</style>
