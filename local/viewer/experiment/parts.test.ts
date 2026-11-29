import { describe, expect, test } from 'bun:test';
import {
  coefTex,
  dotTex,
  equationTex,
  featureTex,
  arcTicks,
  flatRows,
  gateDomain,
  gridEdges,
  levelsOn,
  gateColor,
  gateTex,
  membraneTex,
  modelTex,
  partTex,
  pcaTex,
  spaceOn,
  symmetricLimit,
  windowOf,
} from './parts.ts';

describe('SINDy の右辺の式', () => {
  // sympy の sp.latex の出力そのまま（研究コードの part.json から）。
  const alpha = String.raw`\alpha_{n traub}{\left(V \right)}`;
  const beta = String.raw`\beta_{n traub}{\left(V \right)}`;

  test('項は下付きの区画の型の名前を落とし、下付きに空白の無い記号は変えない', () => {
    expect(featureTex(`z_{1} ${alpha}`)).toBe(String.raw`z_{1} \alpha_{n}{\left(V \right)}`);
    expect(featureTex('z_{1}')).toBe('z_{1}');
  });

  test('時間微分の点は下付きの付いた記号の本体に付ける', () => {
    expect(dotTex('z_{1}')).toBe(String.raw`\dot{z}_{1}`);
    expect(dotTex('V')).toBe(String.raw`\dot{V}`);
  });

  test('係数は有効 3 桁、桁の外れた値は 10 の冪', () => {
    expect(coefTex(-1.0466)).toBe('-1.05');
    expect(coefTex(0.0012)).toBe(String.raw`1.20\times 10^{-3}`);
  });

  test('レートの因子ごとに 1 行で括弧でくくり、0 の係数とレートの無い項の 0 は落とす', () => {
    const tex = equationTex({
      target: 'z_{1}',
      groups: [
        {
          rate: alpha,
          terms: [
            { monomial: '1', xi: 1 },
            { monomial: 'z_{1}', xi: -1 },
          ],
        },
        {
          rate: beta,
          terms: [
            { monomial: '1', xi: 0 },
            { monomial: 'z_{1}', xi: -0.5 },
          ],
        },
        {
          rate: '',
          terms: [
            { monomial: 'V', xi: 0 },
            { monomial: '1', xi: -2 },
            { monomial: 'z_{1}', xi: 3 },
          ],
        },
      ],
    });
    expect(tex).toBe(
      String.raw`\begin{aligned}\dot{z}_{1} &= \alpha_{n}{\left(V \right)}\left(1.00 -1.00\,z_{1}\right) \\ &\quad + \beta_{n}{\left(V \right)}\left(-0.500\,z_{1}\right) \\ &\quad - 2.00 +3.00\,z_{1}\end{aligned}`,
    );
  });

  test('係数がすべて 0 なら右辺は 0', () => {
    expect(equationTex({ target: 'z_{1}', groups: [{ rate: '', terms: [{ monomial: '1', xi: 0 }] }] })).toBe(
      String.raw`\dot{z}_{1} = 0`,
    );
  });
});

test('時間の範囲は系列の中に収め、幅 0 か系列より広ければ全体', () => {
  expect(windowOf(8500, 1000, 9000)).toEqual([8000, 9000]);
  expect(windowOf(-5, 200, 9000)).toEqual([0, 200]);
  expect(windowOf(300, 0, 9000)).toEqual([0, 9000]);
  expect(windowOf(0, 1000, 500)).toEqual([0, 500]);
});

test('ゲートの色は細胞の全ゲートの並びの位置で決め、区画を添えた線も同じ色', () => {
  const order = ['M', 'N', 'H'];
  const palette = ['a', 'b', 'c'];
  expect(gateColor('H', order, palette)).toBe('c');
  expect(gateColor('N（soma）', order, palette)).toBe('b');
  expect(gateColor('X', order, palette)).toBeUndefined();
});

describe('学習器の ODE の式', () => {
  test('ゲートの記号は小文字で、1 文字でなければ立体', () => {
    expect(gateTex('H')).toBe('h');
    expect(gateTex('XI')).toBe(String.raw`\chi`);
    expect(gateTex('AB')).toBe(String.raw`\mathrm{ab}`);
  });

  test('学習器の式は潜在の微分と decoder の 2 行で、KAM は群のゲートの和と定常値、ほかは種類の名前', () => {
    expect(partTex({ compressor: 'kam', rhs: 'kam', gates: ['H', 'N'], latents: 1 })).toBe(
      String.raw`\begin{aligned}\dot{\psi} &= \sum_{i \in \{h, n\}} \alpha_i\,\frac{k_i(V)\,[\bar{x}_i(V) - \bar{x}_i(\psi)]}{\bar{x}_i'(\psi)} \\ (\hat{h}, \hat{n}) &= (\bar{h}(\psi), \bar{n}(\psi))\end{aligned}`,
    );
    expect(partTex({ compressor: 'ae', rhs: 'sindy', gates: ['H'], latents: 1 })).toBe(
      String.raw`\begin{aligned}\dot{z}_{1} &= \Xi\,\Theta(z_{1}, V) \\ \hat{h} &= \mathrm{AE\_dec}(z_{1})\end{aligned}`,
    );
  });

  test('モデルの式は群の番号を潜在に付けて並べ、吸収したゲートは定常値 x̄(V)、膜電位の式は置き換えたゲートにハット', () => {
    const tex = modelTex(
      [
        { compressor: 'pca', rhs: 'sindy', gates: ['H', 'N'], latents: 1 },
        { compressor: 'kam', rhs: 'kam', gates: ['A', 'C'], latents: 1 },
      ],
      ['M'],
      'hh',
    );
    expect(tex).toContain(
      String.raw`\dot{z}_{1} &= \Xi_{1}\,\Theta(z_{1}, V) \\ (\hat{h}, \hat{n}) &= \mathrm{PCA\_dec}(z_{1})`,
    );
    expect(tex).toContain(String.raw`(\hat{a}, \hat{c}) &= (\bar{a}(\psi_{2}), \bar{c}(\psi_{2}))`);
    expect(tex).toContain(String.raw`\hat{m} &= \bar{m}(V) \\ C\,\dot{V} &= `);
    expect(tex).toContain(String.raw`\hat{m}^{3} \hat{h}\,`);
    expect(tex).toContain(String.raw`\hat{n}^{4}`);
  });

  test('膜電位の式は区画の型の電流を書き下し、群のゲートにだけハットを付ける', () => {
    const rows = membraneTex('traub', ['H', 'XI']);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toContain(String.raw`m^{2} \hat{h}\,`);
    expect(rows[2]).toBe(String.raw`&\quad - g_{C}\, c \min(1, \hat{\chi}/250)\,(V - E_{K})`);
  });

  test('PCA の encoder は潜在ごと、decoder はゲートごとに、平均と向きの数値で書く', () => {
    expect(pcaTex(['H', 'N'], [[0.6, -0.8]], [0.5, 0.25])).toBe(
      String.raw`\begin{aligned}z_{1} &= 0.600\,(h - 0.500) - 0.800\,(n - 0.250) \\ \hat{h} &= 0.500 + 0.600\,z_{1} \\ \hat{n} &= 0.250 - 0.800\,z_{1}\end{aligned}`,
    );
  });
});

describe('ゲートの空間', () => {
  test('ゲート 2 本の平面へ写し、圧縮の軸の点には z を添える', () => {
    const space = {
      axes: [
        {
          latent: 'z1',
          points: [
            [0, 0.1, 0.2],
            [1, 0.9, 0.8],
          ],
          z: [-1, 1],
        },
      ],
      data: [{ label: 'soma', points: [[0.5, 0.6, 0.7]] }],
      levels: [],
    };
    expect(spaceOn(space, 2, 0)).toEqual({
      data: [{ label: 'soma', points: [{ x: 0.7, y: 0.5 }] }],
      axes: [
        {
          latent: 'z1',
          points: [
            { x: 0.2, y: 0, z: -1 },
            { x: 0.8, y: 1, z: 1 },
          ],
        },
      ],
    });
  });

  test('等高線の格子は 1 列に並べ、null は NaN に、縦横が逆なら転置する。組が無ければ null', () => {
    const level = {
      x: 0,
      y: 1,
      xs: [0, 1],
      ys: [10, 20, 30],
      latents: [
        {
          latent: 'z1',
          values: [
            [1, 2],
            [3, null],
            [5, 6],
          ],
        },
      ],
    };
    const space = { axes: [], data: [], levels: [level] };
    expect(levelsOn(space, 0, 1)).toEqual({
      xs: [0, 1],
      ys: [10, 20, 30],
      latents: [{ latent: 'z1', values: [1, 2, 3, NaN, 5, 6] }],
    });
    expect(levelsOn(space, 1, 0)).toEqual({
      xs: [10, 20, 30],
      ys: [0, 1],
      latents: [{ latent: 'z1', values: [1, 3, 5, 2, NaN, 6] }],
    });
    expect(levelsOn(space, 0, 2)).toBeNull();
  });

  test('格子の点が描く範囲の中心に来るよう、端を間隔の半分ずつ外へ出す', () => {
    expect(gridEdges([0, 0.5, 1])).toEqual([-0.25, 1.25]);
  });

  test('範囲は軌道の幅を 5% 広げ、0〜1 に収める。点が無ければ 0〜1', () => {
    expect(gateDomain([0.2, 0.4])).toEqual([0.19, 0.41000000000000003]);
    expect(gateDomain([0, 1])).toEqual([0, 1]);
    expect(gateDomain([])).toEqual([0, 1]);
  });

  test('目盛りは軸を図の上の長さで等分した点で、z はその点で線形に補う', () => {
    const points = [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: 10 },
      { x: 1, y: 1, z: 100 },
    ];
    expect(arcTicks(points, 2, 1, 1)).toEqual([
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: 10 },
      { x: 1, y: 1, z: 100 },
    ]);
    expect(arcTicks(points, 4, 1, 1).map(t => t.z)).toEqual([0, 5, 10, 55, 100]);
  });

  test('縦の縮尺が小さい図では、縦の動きを長く測る', () => {
    const points = [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: 1 },
      { x: 1, y: 0.1, z: 2 },
    ];
    expect(arcTicks(points, 2, 1, 0.1).map(t => t.z)).toEqual([0, 1, 2]);
  });
});

describe('右辺の格子', () => {
  test('格子は行ごとに続けた 1 列にし、null は NaN にする', () => {
    expect(
      flatRows([
        [1, 2],
        [null, 4],
      ]),
    ).toEqual([1, 2, NaN, 4]);
  });

  test('色の範囲の端は絶対値の分位で、外れた大きな値に取られない', () => {
    expect(symmetricLimit([-1, 2, -3, 4, 1000], 0.75)).toBe(4);
    expect(symmetricLimit([0, 0], 0.95)).toBe(1);
    expect(symmetricLimit([], 0.95)).toBe(1);
  });
});
