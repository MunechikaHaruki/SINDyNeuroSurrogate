<!-- スライドを読む声の設定：話者、速さ、休み、読み方の辞書。変えるとすぐ次に読む音から効き、ファイル（frontmatter の voice）にも書く。 -->
<script lang="ts">
  import { speakers, type Speaker, type Voice } from '../app/voice.ts';

  let { voice, editable, ontune }: { voice: Voice; editable: boolean; ontune: (patch: Partial<Voice>) => void } = $props();

  /** 話者の一覧。VOICEVOX が開いていなければ空で、今の声だけを出す。 */
  let all = $state.raw<Speaker[]>([]);
  const list = () => void speakers().then(found => (all = found), () => {});
  $effect(list);

  const SEPARATOR = '／';
  const chosen = $derived(voice.speaker + SEPARATOR + voice.style);
  const known = $derived(all.some(s => s.name === voice.speaker && s.styles.some(t => t.name === voice.style)));
  /** 選んだ声。話者の名前にも ／ が入りうるので、一覧から引く。 */
  function pick(value: string): void {
    for (const s of all) for (const t of s.styles) if (s.name + SEPARATOR + t.name === value) ontune({ speaker: s.name, style: t.name });
  }

  const NUMBERS = [
    { key: 'speed', label: '速さ', unit: '', min: 0.5, max: 2, step: 0.1 },
    { key: 'pause', label: '文の間', unit: '秒', min: 0, max: 10, step: 0.1 },
    { key: 'slidePause', label: 'めくる間', unit: '秒', min: 0, max: 10, step: 0.1 },
  ] as const;
  /** 範囲の中の数だけを受け、外れていれば元の値に戻す。 */
  function tune(key: (typeof NUMBERS)[number]['key'], input: HTMLInputElement): void {
    const value = input.valueAsNumber;
    if (Number.isFinite(value) && value >= Number(input.min) && value <= Number(input.max)) ontune({ [key]: value });
    else input.value = String(voice[key]);
  }

  const words = $derived(Object.entries(voice.readings ?? {}));
  let word = $state('');
  let reading = $state('');
  /** 辞書の 1 語を置き換える。読みが空なら消す。並びは変えない。 */
  const reword = (target: string, next: string) =>
    ontune({ readings: Object.fromEntries(words.flatMap(([w, r]) => (w !== target ? [[w, r]] : next.trim() ? [[w, next.trim()]] : []))) });
  function add(event: SubmitEvent): void {
    event.preventDefault();
    if (!word.trim() || !reading.trim()) return;
    ontune({ readings: { ...voice.readings, [word.trim()]: reading.trim() } });
    word = reading = '';
  }
</script>

<fieldset class="voice" disabled={!editable}>
  <label>声
    <select value={chosen} onfocus={list} onchange={e => pick(e.currentTarget.value)}>
      {#if !known}<option value={chosen}>{chosen}</option>{/if}
      {#each all as s (s.name)}
        <optgroup label={s.name}>
          {#each s.styles as t (t.id)}<option value={s.name + SEPARATOR + t.name}>{s.name}{SEPARATOR}{t.name}</option>{/each}
        </optgroup>
      {/each}
    </select>
  </label>
  {#each NUMBERS as { key, label, unit, min, max, step } (key)}
    <label>{label}<input type="number" {min} {max} {step} value={voice[key]} onchange={e => tune(key, e.currentTarget)} />{unit}</label>
  {/each}
  <details>
    <summary>読み方 {words.length} 語</summary>
    <div class="words">
      {#each words as [w, r] (w)}
        <span>{w}</span>
        <input type="text" value={r} aria-label={`${w} の読み`} onchange={e => reword(w, e.currentTarget.value)} />
        <button type="button" aria-label={`${w} を消す`} onclick={() => reword(w, '')}>消す</button>
      {/each}
      <form onsubmit={add}>
        <input type="text" placeholder="原稿の語" aria-label="足す語" bind:value={word} />
        <input type="text" placeholder="カタカナの読み" aria-label="足す語の読み" bind:value={reading} />
        <button type="submit">足す</button>
      </form>
    </div>
  </details>
</fieldset>

<style>
  .voice {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 0.9rem;
    margin: 0;
    padding: 0;
    border: 0;
    font-size: 0.85rem;
  }
  label {
    display: flex;
    white-space: nowrap;
    align-items: center;
    gap: 0.4rem;
  }
  select,
  input {
    min-width: 0;
    padding: 0.2rem 0.4rem;
    border: 1px solid rgb(0 0 0 / 0.15);
    border-radius: 0.4rem;
    background: white;
    font-size: inherit;
  }
  select {
    width: 10.5rem;
  }
  input[type='number'] {
    width: 3.4rem;
    font-variant-numeric: tabular-nums;
  }
  details {
    position: relative;
  }
  summary {
    white-space: nowrap;
    cursor: pointer;
  }
  .words {
    position: absolute;
    z-index: 20;
    top: calc(100% + 0.5rem);
    right: 0;
    display: grid;
    grid-template-columns: 9rem 14rem auto;
    align-items: center;
    gap: 0.4rem;
    padding: 0.75rem;
    border: 1px solid rgb(0 0 0 / 0.15);
    border-radius: 0.5rem;
    background: white;
    box-shadow: 0 4px 16px rgb(0 0 0 / 0.12);
  }
  button {
    align-self: center;
    padding: 0.2rem 0.6rem;
    white-space: nowrap;
  }
  form {
    display: contents;
  }
</style>
