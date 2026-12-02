// 入力の選び方の表。系列の名前（`<ネット>-<電流>-in.<注入する区画>-sub.<置き換える区画>`、名前の付け方は宣言の AGENTS.md）を欄に分け、
// 実験の入力どうしで違う欄だけを列にする。電流は、全部の入力で同じ値（`.<パラメータ>=<値>`）を落とす。学習の系列は比べる相手に入れない。

/** 系列の名前の欄。 */
export type SeriesParts = { net: string; current: string; stim: string; targets: string };
/** 表の 1 行。cells は heads と同じ順の文字。 */
export type SeriesRow = { name: string; train: boolean; cells: string[] };

const HEADS: { key: keyof SeriesParts; label: string }[] = [
  { key: 'net', label: 'ネット' },
  { key: 'current', label: '電流' },
  { key: 'stim', label: '注入' },
  { key: 'targets', label: '置き換える区画' },
];

/** 系列の名前を欄に分ける。形に合わなければ null（電流の値には − が入りうるので、前と後ろから区切る）。 */
export function partsOf(name: string): SeriesParts | null {
  const match = /^([^-]+)-(.+)-in\.([^-]+)-sub\.([^-]+)$/.exec(name);
  if (!match) return null;
  return { net: match[1], current: match[2], stim: match[3], targets: match[4] };
}

/** 電流の名前から、全部の入力で同じ `<パラメータ>=<値>` を落とす。種類（先頭）は残す。 */
function shortCurrent(current: string, common: Set<string>): string {
  const [kind, ...values] = current.split(/\.(?=[a-z_]+=)/);
  const kept = values.filter(v => !common.has(v));
  return [kind, ...kept].join(' ');
}

/** 入力の名前の並びを表にする。学習の系列（trains）を除いた入力どうしで違う欄だけを列にし、全部同じなら電流だけを出す。 */
export function seriesTable(names: string[], trains: Set<string>): { heads: string[]; rows: SeriesRow[] } {
  const parsed = new Map<string, SeriesParts>();
  for (const name of names) {
    const parts = partsOf(name);
    if (parts) parsed.set(name, parts);
  }
  const compared = names.filter(n => !trains.has(n) && parsed.has(n));
  let keys = HEADS.filter(h => new Set(compared.map(n => parsed.get(n)![h.key])).size > 1);
  if (keys.length === 0) keys = HEADS.filter(h => h.key === 'current');
  // 電流の値のうち、比べる入力の全部が持つものは落とす
  const tokenSets = compared.map(
    n =>
      new Set(
        parsed
          .get(n)!
          .current.split(/\.(?=[a-z_]+=)/)
          .slice(1),
      ),
  );
  const common = new Set<string>();
  if (tokenSets.length > 1) for (const t of tokenSets[0]) if (tokenSets.every(s => s.has(t))) common.add(t);
  const rows: SeriesRow[] = [];
  for (const name of names) {
    const parts = parsed.get(name);
    const train = trains.has(name);
    if (!parts) {
      rows.push({ name, train, cells: keys.map((_, i) => (i === 0 ? name : '')) });
      continue;
    }
    const cells = keys.map(h => (h.key === 'current' && !train ? shortCurrent(parts.current, common) : parts[h.key]));
    rows.push({ name, train, cells });
  }
  return { heads: keys.map(h => h.label), rows };
}
