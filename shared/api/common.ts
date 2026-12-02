// 画面の口が共通に使う形：線と時間の範囲と run の状態。
export type { State } from '../spec.ts';

/** 線の 1 点。 */
export type Point = { x: number; y: number };
/** 線 1 本。 */
export type Line = { label: string; points: Point[] };
/** 時間の範囲 [ms]。省けば系列の全体。 */
export type Window = [number, number];
