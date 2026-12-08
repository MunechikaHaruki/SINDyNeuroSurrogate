// ビューアを置いた画面が持つ口への頼み方。手元のファイルを読み書きする用（修論を組む ./thesis.ts、スライドの原稿 ./script.ts）に使う。

/** 頼み方を JSON で POST する fetch の設定。keepalive は、ページを閉じても送り切る。 */
export const posted = (body: unknown, keepalive = false): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
  keepalive,
});

/** 口へ頼む。断られれば、その文（typst の誤りなど）で投げる。 */
export async function askHost<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (response.ok) return (await response.json()) as T;
  const text = await response.text();
  let message = text;
  try {
    message = (JSON.parse(text) as { message: string }).message;
  } catch {
    // JSON でない応答は本文のまま出す
  }
  throw new Error(message);
}
