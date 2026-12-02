// ビューアの図の色。Plot や Mermaid など CSS のクラスが届かない描画はこの値を使う。Tailwind の色（text-green など）は置いた画面が持つ。
export const PALETTE = {
  /** ページと操作欄の地 */
  paper: '#f8f7f2',
  ink: '#273530',
  green: '#2d7565',
  rust: '#ae5939',
  blue: '#5a6fa3',
  amber: '#e0a526',
  sky: '#2f6db5',
  violet: '#8a4fb0',
  /** 補助線、つながりの線、符号 0 */
  neutral: '#929f93',
  /** 図の中の添え字（列の名前、線の重み、目盛り） */
  subtle: '#68736d',
  /** 軸の 0 の線など、地に近い線 */
  line: '#dce1d8',
} as const;

/** 折れ線と曲線の系列の色。並べた順に使う。 */
export const SERIES = [
  '#1f2a26',
  '#c26935',
  PALETTE.blue,
  '#8a7f3b',
  '#2f8f8a',
  '#a3496b',
  '#7a5230',
  '#6f9a3d',
  '#7b61a8',
];

/** ゲートの線の色。細胞の全ゲートの並び order での位置で決め、学習データのページと同じゲートを同じ色にする。区画の名前を添えた線（H（soma））も同じゲートの色。 */
export function gateColor(label: string, order: string[], palette: readonly string[]): string | undefined {
  const index = order.indexOf(label.replace(/（.*）$/, ''));
  return index < 0 ? undefined : palette[index % palette.length];
}
