// 選んだものを頼むときの間合い（止まってから頼む、替わったら取り消す）と、画面をまたいで共有する選び方。
// 学習データの上の時間の範囲は、学習器とモデルのページで共有する（学習器を替えても同じ範囲で見比べられるように）。

/** 点や区画を動かしている間は頼まず、止まってからこれだけ待って頼む [ms]。 */
export const SETTLE = 150;

/** 読み込み 1 つを delay [ms] 待ってから始め、答えか誤りの文を set に渡す。返す関数で取り消す（$effect の後始末に返す）。 */
export function later<T>(read: () => Promise<T>, set: (value: T | string) => void, delay = 0): () => void {
  let alive = true;
  const go = () =>
    read()
      .then(value => alive && set(value))
      .catch(e => alive && set(e instanceof Error ? e.message : String(e)));
  const timer = delay > 0 ? setTimeout(go, delay) : undefined;
  if (delay <= 0) go();
  return () => {
    alive = false;
    clearTimeout(timer);
  };
}

/** 学習データの上の時間の範囲の幅 [ms]（0 は全体）と始まり [ms]。学習器とモデルのページで共有する。 */
export const span = $state({ width: 1000, start: 0 });
