// スライドの原稿と声の設定の、画面の側の状態。書き換えは手を止めたときに自分でファイルへ書く（./script.ts）。保存のボタンは無い。
import { rewrite, written } from './script.ts';
import type { Voice } from './voice.ts';

/** 打つ手が止まってから、ファイルに書くまで [ms]。 */
const SAVE_AFTER = 700;
const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e));

export class Scripts {
  /** スライドの順の原稿。無いスライドは空。 */
  texts = $state<string[]>([]);
  voice = $state.raw<Voice | undefined>();
  /** 書き戻せるか。口が無いか、ファイルを読めていない間は読むだけ。 */
  editable = $state(false);
  /** ファイルとの差。 */
  status = $state<'同じ' | '書きかけ' | '保存中'>('同じ');
  trouble = $state('');

  #name: string;
  /** ファイルにある（か、今送っている）原稿。 */
  #saved: string[] = [];
  #timer: ReturnType<typeof setTimeout> | undefined;
  /** 送っている書き込み。前の書き込みが終わってから次を送る。 */
  #queue: Promise<void> = Promise.resolve();

  /** 最初は svx を組んだ画面から読んだ原稿と声を出す。 */
  constructor(name: string, voice: Voice | undefined) {
    this.#name = name;
    this.voice = voice;
  }

  /** 画面の原稿を入れ、ファイルの今の中身（改行もそのまま）に差し替える。読めたら書けるようになる。 */
  async start(shown: string[]): Promise<void> {
    this.texts = shown;
    try {
      const file = await written(this.#name);
      if (!file) return;
      if (file.scripts.length !== shown.length)
        throw new Error(`スライドの数が、画面は ${shown.length} 枚、ファイルは ${file.scripts.length} 枚で合わない。画面を読み直す`);
      this.texts = file.scripts;
      this.#saved = [...file.scripts];
      this.voice = file.voice;
      this.editable = true;
    } catch (e) {
      this.trouble = messageOf(e);
    }
  }

  /** at 枚目の原稿を書き換える。 */
  edit(at: number, text: string): void {
    this.texts[at] = text;
    this.status = '書きかけ';
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => this.flush(), SAVE_AFTER);
  }

  /** 声の設定を書き換える。 */
  tune(patch: Partial<Voice>): void {
    if (!this.voice) return;
    const voice = { ...this.voice, ...patch };
    this.voice = voice;
    this.#send(() => rewrite({ name: this.#name, voice }));
  }

  /** 書きかけの原稿を全部ファイルに書く。last はページを閉じるときで、前の書き込みを待たずに送る。 */
  flush(last = false): void {
    clearTimeout(this.#timer);
    if (!this.editable) return;
    for (const at of this.texts.keys()) {
      if (last) this.#write(at, true)?.catch(() => {});
      else if (this.texts[at]!.trim() !== this.#saved[at]) this.#send(() => this.#write(at));
    }
    // 断られた文を元に戻したときは、送るものが無いまま片付く
    if (!last && this.status === '書きかけ' && !this.#dirty()) {
      this.trouble = '';
      this.#settle();
    }
  }

  #dirty = () => this.texts.some((text, at) => text.trim() !== this.#saved[at]);
  #settle = () => (this.status = this.#dirty() ? '書きかけ' : '同じ');

  /** at 枚目を書く。断られたら、ファイルは前のままだと覚え直す。 */
  #write(at: number, last = false): Promise<unknown> | undefined {
    const from = this.#saved[at]!;
    const to = this.texts[at]!.trim();
    if (from === to) return undefined;
    this.#saved[at] = to;
    return rewrite({ name: this.#name, at, from, to }, last).catch(e => {
      if (this.#saved[at] === to) this.#saved[at] = from;
      throw e;
    });
  }

  #send(write: () => Promise<unknown> | undefined): void {
    this.#queue = this.#queue.then(async () => {
      this.status = '保存中';
      try {
        await write();
        this.trouble = '';
      } catch (e) {
        this.trouble = `保存できない：${messageOf(e)}`;
      }
      this.#settle();
    });
  }
}
