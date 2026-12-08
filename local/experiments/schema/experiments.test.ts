import { expect, test } from 'bun:test';
import { groupings, inputOf, partOf, patched } from './base.ts';
import { build, plansOf } from './schema.ts';

/** 系列の基準からの差分（宣言の YAML と同じ書き方）。名前は traub1-steady-in.soma-sub.soma と中身から付く。 */
const STEADY = { sweep: { value: [0, 5] } };
/** モデルの基準への差分（宣言の models の 1 行と同じ書き方）。 */
const KAM = { parts: { group: { compressor: 'kam', rhs: 'kam', rhs_params: { library_specs: null } } } };
const PCA = { parts: { group: { compressor: 'pca' } } };
const PCA_D2 = { parts: { group: { compressor: 'pca', d: 2 } } };

test('an experiment runs the product of its models, groupings and series', () => {
  const plan = build('test', 't', {
    description: 'd',
    models: [KAM, PCA_D2],
    groupings: ['h+n', 'a+c'],
    sim: [STEADY],
  });
  expect(plan.pairs.map(p => `${p.model}×${p.series}`)).toEqual([
    'kam.h+n×traub1-steady-in.soma-sub.soma',
    'kam.a+c×traub1-steady-in.soma-sub.soma',
    'pca-sindy-d2.h+n×traub1-steady-in.soma-sub.soma',
    'pca-sindy-d2.a+c×traub1-steady-in.soma-sub.soma',
  ]);
  expect(plan.models.map(m => [m.method, m.grouping, m.config.groups[0].d])).toEqual([
    ['kam', 'h+n', 1],
    ['kam', 'a+c', 1],
    ['pca-sindy-d2', 'h+n', 2],
    ['pca-sindy-d2', 'a+c', 2],
  ]);
  expect(plan.series['traub1-steady-in.soma-sub.soma'].sweep).toEqual({ param: 'value', values: [0, 5] });
  const single = build('test', 't', { description: 'd', models: [PCA], groupings: ['h+n'], sim: [{}] });
  expect(single.series['traub1-steady-in.soma-sub.soma'].sweep).toBeNull();
});

test('every grouping of the gates can be spanned', () => {
  const names = groupings(['h', 'n', 'a', 'c']);
  expect(names.length).toBe(14);
  expect(names).toContain('h+n_a+c');
  expect(names).toContain('h+c_n+a');
  expect(names[names.length - 1]).toBe('h+n+a+c');
});

test('a diff is a JSON merge patch: objects merge field by field, null removes a field, arrays and values replace', () => {
  expect(patched({ a: { b: 1, c: [1, 2] }, d: 1 }, { a: { c: [3] }, d: null, e: 2 })).toEqual({
    a: { b: 1, c: [3] },
    e: 2,
  });
  const ude = partOf({ group: { compressor: 'ae', rhs: 'ude', rhs_params: { library_specs: null, epochs: 3 } } });
  expect(ude.group.rhs_params).toEqual({ epochs: 3 });
});

test("the experiment's fit is laid over every learner's training current", () => {
  const plan = build('test', 't', {
    description: 'd',
    models: [KAM, PCA],
    fits: [{ 'sim.fit': { input: { spec: { target: 'traub19', current_params: { duration: 1000, seed: 2 } } } } }],
    groupings: ['h+n'],
    sim: [STEADY],
  });
  expect(() => build('test', 't', { description: 'd', models: [KAM, KAM], groupings: ['h+n'], sim: [STEADY] })).toThrow(
    /二つ/,
  );
  for (const m of plan.models)
    expect(m.config.data).toMatchObject({ target: 'traub19', current_params: { duration: 1000, seed: 2 } });
});

test('a diff may only write what the sent shape has, and errors name where they come from', () => {
  expect(() => partOf({ grop: { d: 2 } }, [], 'ここ：', 'x')).toThrow(/^ここ：学習器 x に差分/);
  expect(() => partOf({ group: { compresor: 'ae' } })).toThrow();
  expect(() => partOf({}, [{ input: { spec: { traget: 'traub' } } }])).toThrow();
  expect(() => inputOf({ replace: ['soma'] })).toThrow();
  // resolve が埋める欄（基準で null）は差分で書けない
  expect(() => partOf({ group: { gates: ['H'] } })).toThrow();
  expect(() => partOf({ cell: 'Traub' })).toThrow();
  expect(() => inputOf({ model: { surrogate: 'abc' } })).toThrow();
  expect(() => inputOf({ format: 1 })).toThrow();
  expect(() => partOf({}, [{ model: { replace_targets: ['c05'] } }])).toThrow(/sim\.fit\.json/);
  expect(inputOf({ input: { spec: { current_params: { seed: 3 } } } }).series.spec.current_params).toMatchObject({
    duration: 300,
    seed: 3,
  });
});

test('the declaration file lists whole experiments with a description in the written order, and anything else is refused', () => {
  const doc = (experiments: unknown) => [{ description: 'test' }, { experiments }];
  const one = { description: 'd', models: [KAM], groupings: ['h+n'], sim: [STEADY] };
  expect(plansOf(doc({ b: one, a: one })).map(p => [p.id, p.description])).toEqual([
    ['b', 'd'],
    ['a', 'd'],
  ]);
  const wrong = [
    doc({}),
    doc({ e: { models: [KAM], groupings: ['h+n'], sim: [STEADY] } }),
    doc({ e: { ...one, description: '発火は 3 回' } }),
    doc({ e: { description: 'd', models: [KAM], groupings: ['h+n'] } }),
    doc({ e: { ...one, part: {} } }),
    doc({ e: { ...one, models: [{ parts: { group: { compressor: 'kam', rhs: 'sindy' } } }] } }),
    [{ description: 'test' }, { groups: { g: { description: 'x', experiments: { e: one } } } }],
    [{ description: 'x', extra: 1 }, { experiments: { e: one } }],
  ];
  for (const w of wrong) expect(() => plansOf(w)).toThrow();
});

test('series that differ only in what they replace share the current, and series names are unique', () => {
  const plan = build('test', 't', {
    description: 'd',
    models: [KAM],
    groupings: ['h+n'],
    sim: [
      { input: { spec: { target: 'traub19' } } },
      { input: { spec: { target: 'traub19' } }, model: { replace_targets: ['c05', 'c07', 'soma', 'c09', 'c11'] } },
    ],
  });
  expect(Object.keys(plan.series)).toEqual([
    'traub19-steady-in.soma-sub.soma',
    'traub19-steady-in.soma-sub.c05+c07+soma+c09+c11',
  ]);
  expect(plan.series['traub19-steady-in.soma-sub.soma'].spec).toEqual(
    plan.series['traub19-steady-in.soma-sub.c05+c07+soma+c09+c11'].spec,
  );
  expect(() =>
    build('test', 't', { description: 'd', models: [KAM], groupings: ['h+n'], sim: [STEADY, STEADY] }),
  ).toThrow(/二つ/);
});

test('a bench measures the original and every model on each of its series', () => {
  const plan = build('test', 't', {
    description: 'd',
    models: [KAM],
    groupings: ['h+n'],
    sim: [STEADY],
    bench: { series: ['traub1-steady-in.soma-sub.soma'], cells: [1024], ncu: false },
  });
  expect(plan.benches.map(b => b.name)).toEqual([
    'original@traub1-steady-in.soma-sub.soma',
    'kam.h+n@traub1-steady-in.soma-sub.soma',
  ]);
  const missing = { series: ['nowhere'], cells: [1024] as [number], ncu: false };
  expect(() =>
    build('test', 't', { description: 'd', models: [KAM], groupings: ['h+n'], sim: [STEADY], bench: missing }),
  ).toThrow();
});

test('each fit makes its own learned learner, named by its net and compartment unless it is the base, while KAM stays one', () => {
  const plan = build('test', 't', {
    description: 'd',
    models: [KAM, PCA],
    fits: [{}, { 'sim.fit': { input: { spec: { target: 'traub1' } } } }, { train_comp: 'c07' }],
    groupings: ['h+n'],
    sim: [STEADY],
  });
  expect(plan.methods).toEqual(['kam', 'pca-sindy', 'pca-sindy-fit-traub1-soma', 'pca-sindy-fit-traub19-c07']);
  const c07 = plan.models.find(m => m.method === 'pca-sindy-fit-traub19-c07')!;
  expect(c07.config.train_comp).toBe('c07');
  expect(() =>
    build('test', 't', { description: 'd', models: [PCA], fits: [{}, { train_comp: 'soma' }], groupings: ['h+n'], sim: [STEADY] }),
  ).toThrow(/二つ/);
});

test('a GPU bench measures the original and the named models, or every model when none is named', () => {
  const series = ['traub1-steady-in.soma-sub.soma'];
  const measured = (models?: string[]) =>
    build('test', 't', {
      description: 'd',
      models: [KAM, PCA],
      groupings: ['h+n'],
      sim: [STEADY],
      bench: { series, ...(models && { models }), cells: [4], ncu: false },
    }).benches.map(b => b.model);
  expect(measured()).toEqual([null, 'kam.h+n', 'pca-sindy.h+n']);
  expect(measured(['kam.h+n'])).toEqual([null, 'kam.h+n']);
  expect(() => measured(['ae-sindy.h+n'])).toThrow(/ae-sindy/);
});
