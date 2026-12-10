// 発表の口（talk）の中継。deck が送った位置と原稿と、iPad で押されたものを覚えて渡すだけで、保存はしない（API を起こし直せば消え、deck が原稿を送り直す）。
// runs は読まない。iPad の画面（./pad.html）は ../serve.ts が GET /talk で返す。
import type { TalkCommand, TalkDeck, TalkReply, TalkRequest, TalkSlide } from '../../shared/api/talk.ts';

/** 押したものを溜めておく数（deck が離れている間に押されても、めくりすぎないよう古いものから捨てる）。 */
const QUEUE = 3;

/** 中継 1 つ。 */
export function relay(): (body: TalkRequest) => TalkReply {
  let slide: TalkSlide | null = null;
  let deck: TalkDeck | null = null;
  let seen = 0;
  let commands: TalkCommand[] = [];
  return body => {
    if (body.from === 'deck') {
      slide = body.slide;
      if (body.deck) deck = body.deck;
      seen = Date.now();
      const taken = commands;
      commands = [];
      return { slide, age: 0, version: deck?.version ?? null, deck: null, commands: taken };
    }
    const command = body.command;
    if (command === 'next' || command === 'prev' || (Number.isInteger(command) && (command as number) >= 0))
      commands = [...commands, command as TalkCommand].slice(-QUEUE);
    const version = deck?.version ?? null;
    return {
      slide,
      age: slide ? Date.now() - seen : 0,
      version,
      deck: version !== null && body.have !== version ? deck : null,
      commands: [],
    };
  };
}
