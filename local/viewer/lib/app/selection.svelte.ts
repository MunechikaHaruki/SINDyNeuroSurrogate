// 選び方。系列の 1 点を見るページ（実験のページの系列、入力のページ）が持つ、入力・掃引の点・比べる区画と、止まってから頼む間合い。
// 学習データの上の時間の範囲は、学習器とモデルのページで共有する（学習器を替えても同じ範囲で見比べられるように）。
// 点の数と区画の名前は計算する機械の答え（InputView）が持つので、答えが来たら adopt で合わせる。入力を選び直したら、点を最後（いちばん強い入力）に、区画を計算する機械の既定に戻す。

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

/** 系列の 1 点の選び方。point が -1 なら最後の点、comp が undefined なら計算する機械の既定（最初に置き換える区画）。 */
export class Selection {
  input = $state('');
  point = $state(-1);
  comp = $state<string | undefined>(undefined);
  /** 掃引の点の見出し（答えが来るまでは空）。 */
  points = $state<string[]>([]);
  /** 区画の名前（答えが来るまでは空）。 */
  comps = $state<string[]>([]);

  /** 入力を選ぶ。替わったら点と区画を戻す。 */
  choose(input: string): void {
    if (input === this.input) return;
    this.input = input;
    this.point = -1;
    this.comp = undefined;
    this.points = [];
    this.comps = [];
  }

  /** 答えの入力の見出しと、答えが比べた区画に合わせる。点が範囲の外なら最後の点にする。 */
  adopt(input: { points: string[]; comps: string[] }, comp: string): void {
    this.points = input.points;
    this.comps = input.comps;
    if (this.point < 0 || this.point >= input.points.length) this.point = input.points.length - 1;
    if (this.comp === undefined) this.comp = comp;
  }
}

/** 学習データの上の時間の範囲の幅 [ms]（0 は全体）と始まり [ms]。学習器とモデルのページで共有する。 */
export const span = $state({ width: 1000, start: 0 });
