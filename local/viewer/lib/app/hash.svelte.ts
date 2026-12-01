// URL の # を読む。ビューアを置いた画面の作りに依らず、ブラウザの hashchange と popstate で読み直す。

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
