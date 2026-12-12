// 発表の口（talk）の形。Mac の画面の発表（local/lib/draw/deck.svelte）と iPad の発表者の画面（remote/talk/pad.html）の間を、計算する機械の API が中継する。
// deck は発表している間、今の位置を送り続け、iPad で押された「次へ・前へ」を受け取る。全部のスライドの見出しと原稿（TalkDeck）は、変わったときと中継が持っていないときだけ送る。
// iPad は原稿を一度受け取って手元に持ち、中継に届かなくなっても、手元の原稿を自分でめくって発表を続けられる。

/** 全部のスライドの見出しと原稿の文と要点（<aside class="points"> の箇条書き。無ければ空）と、話す予定の長さ [s]（読み上げで測った長さ。測れなければ字数からの見積もり）。version は中身から作る印で、同じ中身なら同じ。 */
export type TalkDeck = { version: string; titles: string[]; lines: string[][]; points: string[][]; seconds: number[] };

/** 今の位置。at は何枚目（0 始まり）、line は読み上げている文（読んでいなければ null）、started は発表を始めた時刻 [ms]（Unix 時刻）。 */
export type TalkSlide = { at: number; line: number | null; started: number };

/** iPad で押すもの。数は飛ぶ先のスライド（0 始まり。シークバーで選んだもの）。 */
export type TalkCommand = 'next' | 'prev' | number;

/** deck は今の位置と原稿の印を送り、中継が持つ印と違えば原稿も添える。iPad は手元の原稿の印（無ければ null）と、押したものを送る。 */
export type TalkRequest =
  | { from: 'deck'; slide: TalkSlide; version: string; deck?: TalkDeck }
  | { from: 'pad'; have: string | null; command?: TalkCommand };

/** slide は deck が最後に送った位置（まだ無ければ null）、age はそれから経った時間 [ms]、version は中継が持つ原稿の印、
 * deck は iPad の手元の印と違うときだけ返す原稿、commands は deck がまだ受け取っていない押したもの（deck にだけ返し、渡したら消す）。 */
export type TalkReply = {
  slide: TalkSlide | null;
  age: number;
  version: string | null;
  deck: TalkDeck | null;
  commands: TalkCommand[];
};
