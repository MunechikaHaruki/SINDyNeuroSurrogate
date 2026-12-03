// URL の # を読み書きする。ビューアを置いた画面の作りに依らず、ブラウザの hashchange と popstate で読み直す。
// 実験のページは # を `<実験>/<系列>/<重ねるモデルをカンマでつないだもの>` にする（後ろ二つは省ける）。スライドは `slide/<枚>`。

const current = $state({ hash: typeof location === 'undefined' ? '' : location.hash });

if (typeof window !== 'undefined') {
  const read = () => (current.hash = location.hash);
  window.addEventListener('hashchange', read);
  window.addEventListener('popstate', read);
}

/** URL の # の後ろ（デコード済み）。$derived や $effect の中で読めば、# が変わると読み直される。 */
export function hash(): string {
  return decodeURIComponent(current.hash.slice(1));
}

/** URL の # を value に置き換える。履歴は増やさない（戻るで選び直しを一つずつ辿らない）。 */
export function replaceHash(value: string): void {
  if (hash() === value) return;
  history.replaceState(history.state, '', `#${encodeURI(value)}`);
  current.hash = location.hash;
}
