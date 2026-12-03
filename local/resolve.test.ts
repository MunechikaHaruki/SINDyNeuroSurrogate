import { expect, test } from 'bun:test';
import { TESTS, groupsOf, inputOf, learnerName, learnerOf, modelFrom, partOf } from './experiments/schema/base.ts';
import { hashOf, inputKey } from '../shared/hash.ts';
import { pointsOf } from '../shared/spec.ts';
import { modelSpec, partSpec, resolved, stale, simSpec, trainKey } from './resolve.ts';
import { EXPERIMENTS, withTraining } from './experiments/schema/experiments.ts';

/** 宣言の models の 1 行と同じ書き方の、モデルの上書き。 */
const KAM_PART = { group: { compressor: 'kam', rhs: 'kam', rhs_params: { library_specs: null } } };
const L = {
  kam: { parts: KAM_PART },
  'kam-absorb-m': { parts: KAM_PART, absorbed: ['M'] },
  'pca-sindy': { parts: { group: { compressor: 'pca' } } },
  'pca-sindy-d2': { parts: { group: { compressor: 'pca', d: 2 } } },
  'ae-sindy': { parts: { group: { compressor: 'ae' } } },
};

test('the model hash does not depend on the order the config was written in', () => {
  const train = TESTS._test_hh_sindy;
  const { config } = train;
  const reordered = {
    train_comp: config.train_comp,
    groups: config.groups,
    data: config.data,
    form: config.form,
    cell: config.cell,
  };
  expect(hashOf(modelSpec({ name: train.name, config: reordered }))).toBe(hashOf(modelSpec(train)));
});

test('a learner is shared by every model that has its group, whatever the other groups are', () => {
  const alone = modelFrom('pca-sindy.h+n', learnerOf(L['pca-sindy']), 'h+n');
  const paired = modelFrom('pca-sindy.h+n_a+c', learnerOf(L['pca-sindy']), 'h+n_a+c');
  const absorbed = modelFrom('kam-absorb-m.h+n', learnerOf(L['kam-absorb-m']), 'h+n');
  const kam = modelFrom('kam.h+n', learnerOf(L['kam']), 'h+n');
  expect(hashOf(partSpec(paired, paired.config.groups[0]))).toBe(hashOf(partSpec(alone, alone.config.groups[0])));
  expect(hashOf(modelSpec(absorbed))).not.toBe(hashOf(modelSpec(kam)));
  const model = modelSpec(paired);
  if (model.kind !== 'model') throw new Error('model でない');
  expect(model.parts).toHaveLength(2);
});

test('a KAM group is a learner with no training input, shared by every model that has the same group, and KAM is not mixed with trained learners', () => {
  const kam = modelFrom('kam.h+n_a+c', learnerOf(L['kam']), 'h+n_a+c');
  const model = modelSpec(kam);
  if (model.kind !== 'model') throw new Error('model でない');
  expect(model.parts).toHaveLength(2);
  const part = partSpec(kam, kam.config.groups[0]);
  if (part.kind !== 'part') throw new Error('part でない');
  expect([part.input, part.train_comp, part.device]).toEqual([undefined, undefined, 'cpu']);
  const alone = modelFrom('kam.h+n', learnerOf(L['kam']), 'h+n');
  expect(hashOf(partSpec(alone, alone.config.groups[0]))).toBe(hashOf(part));
  const plan = EXPERIMENTS.find(e => e.models.some(m => m.method === 'kam'))!;
  expect(Object.keys(resolved(plan)).some(path => path.startsWith(`${plan.id}/parts/kam.`))).toBe(true);
  const mixed = {
    ...kam,
    config: {
      ...kam.config,
      groups: [kam.config.groups[0], { ...kam.config.groups[1], compressor: 'pca' as const, rhs: 'sindy' as const }],
    },
  };
  expect(() => modelSpec(mixed)).toThrow();
});

test('the training data is the original run of a training series the experiment runs, and every model is also run on it', () => {
  for (const plan of EXPERIMENTS) {
    const files = resolved(plan);
    const originals = new Map<string, string>();
    for (const [path, spec] of Object.entries(files))
      if (spec.kind === 'sim' && spec.model === null) originals.set(inputKey(spec), path);
    for (const m of plan.models) {
      const original = originals.get(trainKey(m));
      expect(original, `${plan.id} の ${m.name} の学習の入力を回さない`).toBeDefined();
      expect(files[original!.replace('/original/', `/${m.name}/`)]).toBeDefined();
    }
  }
});

test('an experiment holds one file per distinct learner', () => {
  for (const plan of EXPERIMENTS) {
    const files = Object.entries(resolved(plan));
    const hashes = files.filter(([path]) => path.startsWith(`${plan.id}/parts/`)).map(([, spec]) => hashOf(spec));
    expect(new Set(hashes).size, `${plan.id} の parts/ に同じ中身のファイルがある`).toBe(hashes.length);
  }
});

test('series that differ only in what they replace send the same input', () => {
  const soma = inputOf({ input: { spec: { target: 'traub19' } } }).series;
  const all = inputOf({ input: { spec: { target: 'traub19' } }, model: { replace_targets: ['soma', 'c00'] } }).series;
  const [a, b] = [soma, all].map(s => simSpec(pointsOf(s)[0].input, s.replace_targets, 't'));
  if (a.kind !== 'sim' || b.kind !== 'sim') throw new Error('sim でない');
  expect(a.input).toEqual(b.input);
  expect(a.model).not.toEqual(b.model);
});

test('a sweep opens into one input per value, named <param>=<value>, and a series without one is the single point', () => {
  const swept = inputOf({ sweep: { value: [0, 2.5] } }).series;
  expect(pointsOf(swept).map(p => [p.name, p.input.spec.current_params.value])).toEqual([
    ['value=0', 0],
    ['value=2.5', 2.5],
  ]);
  expect(pointsOf(inputOf({}).series).map(p => p.name)).toEqual(['single']);
  const plan = EXPERIMENTS.find(e => e.id === 'test-1comp')!;
  const paths = Object.keys(resolved(plan)).filter(p =>
    p.includes('/sim/traub1-steady.duration=100-in.soma-sub.soma/'),
  );
  expect(paths.filter(p => p.includes('/original/'))).toEqual([
    'test-1comp/sim/traub1-steady.duration=100-in.soma-sub.soma/original/value=0.json',
    'test-1comp/sim/traub1-steady.duration=100-in.soma-sub.soma/original/value=10.json',
  ]);
  expect(() => inputOf({ sweep: { value: [0], sigma: [1] } })).toThrow();
  expect(() => inputOf({ sweep: { duration: [100] } })).toThrow(/current_params/);
  expect(() => partOf({ sweep: { value: [0] } })).toThrow();
});

test('a GPU bench assigns the points of its series to the cells in the declared order', () => {
  const plan = EXPERIMENTS.find(e => e.id === 'test-gpu')!;
  const bench = resolved(plan)['test-gpu/bench/original@traub1-steady.duration=100-in.soma-sub.soma.json'];
  if (bench?.kind !== 'bench') throw new Error('bench でない');
  expect(bench.inputs).toEqual(pointsOf(plan.series['traub1-steady.duration=100-in.soma-sub.soma']).map(p => p.input));
});

test('a series with a point equal to a training input is refused', () => {
  const plan = EXPERIMENTS.find(e => e.id === 'test-1comp')!;
  const train = plan.series['fit.traub19-train.duration=1000-in.soma-sub.soma'];
  const { 'fit.traub19-train.duration=1000-in.soma-sub.soma': _, ...declared } = plan.series;
  const clash = { ...train, spec: { ...train.spec, current_params: {} }, sweep: { param: 'duration', values: [1000] } };
  const pairs = plan.pairs.filter(p => p.series !== 'fit.traub19-train.duration=1000-in.soma-sub.soma');
  expect(() => withTraining({ ...plan, series: { ...declared, clash }, pairs })).toThrow(/学習の入力と同じ/);
});

test('a model lays one learner over each group of a grouping', () => {
  expect(groupsOf('h+n_a+c')).toEqual([
    ['H', 'N'],
    ['A', 'C'],
  ]);
  const kam = modelFrom('kam.h+n_a+c', learnerOf(L['kam']), 'h+n_a+c').config;
  expect(kam.groups.map(g => [g.gates, g.compressor, g.rhs, g.d])).toEqual([
    [['H', 'N'], 'kam', 'kam', 1],
    [['A', 'C'], 'kam', 'kam', 1],
  ]);
  expect(
    modelFrom('pca-sindy.h+n', learnerOf(L['pca-sindy']), 'h+n').config.groups[0].rhs_params.library_specs?.length,
  ).toBeGreaterThan(0);
  const pca = modelFrom('pca-sindy.h+n', learnerOf(L['pca-sindy']), 'h+n');
  const ae = modelFrom('ae-sindy.h+n', learnerOf(L['ae-sindy']), 'h+n');
  expect(hashOf(modelSpec(pca))).not.toBe(hashOf(modelSpec(ae)));
  expect([
    partSpec(ae, ae.config.groups[0]).device,
    partSpec(TESTS._test_hh_ae, TESTS._test_hh_ae.config.groups[0]).device,
  ]).toEqual(['gpu', 'cpu']);
  expect(modelFrom('d2', learnerOf(L['pca-sindy-d2']), 'h+n').config.groups[0].d).toBe(2);
  expect(() => partOf({ group: { d: 'two' } })).toThrow();
  expect(() => groupsOf('h+n_a')).toThrow();
  expect(modelFrom('kam-absorb-m.h+n', learnerOf(L['kam-absorb-m']), 'h+n').config.absorbed).toEqual(['M']);
  expect('absorbed' in modelFrom('kam.h+n', learnerOf(L['kam']), 'h+n').config).toBe(false);
  expect(() => modelFrom('kam-absorb-m.m+h', learnerOf(L['kam-absorb-m']), 'm+h')).toThrow();
});

test('a learner is named from what it holds, and its compressor and right-hand side must fit together', () => {
  for (const [name, entry] of Object.entries(L)) expect(learnerName(learnerOf(entry))).toBe(name);
  expect(learnerName(learnerOf({ parts: { group: { compressor: 'ae', d: 5 } } }))).toBe('ae-sindy-d5');
  expect(() => learnerOf({ parts: { group: { compressor: 'kam' } } })).toThrow(/KAM/);
  expect(() => learnerOf({ parts: { group: { compressor: 'kam', rhs: 'kam' } } })).toThrow(/項ライブラリ/);
  expect(() => learnerOf({ parts: { group: { rhs: 'ude', rhs_params: { library_specs: null } } } })).toThrow(/UDE/);
});

test('a series is named from what it holds: net with its compartment count, current with the values changed from the base, where it injects and what it replaces', () => {
  expect(inputOf({}).name).toBe('traub1-steady-in.soma-sub.soma');
  expect(
    inputOf({
      input: { spec: { target: 'traub19', comps: ['c07', 'soma'] } },
      model: { replace_targets: ['c07', 'soma'] },
    }).name,
  ).toBe('traub19.c07+soma-steady-in.soma-sub.c07+soma');
  expect(() => inputOf({ input: { spec: { target: 'traub19', comps: ['c07'] } } })).toThrow(/comps に入れていない/);
  expect(inputOf({ input: { spec: { target: 'traub19' } }, model: { replace_targets: ['c05', 'soma'] } }).name).toBe(
    'traub19-steady-in.soma-sub.c05+soma',
  );
  expect(inputOf({ input: { spec: { target: 'traub19', stim: 'c05' } } }).name).toBe('traub19-steady-in.c05-sub.soma');
  expect(inputOf({ input: { spec: { current_params: { duration: 100 } } } }).name).toBe(
    'traub1-steady.duration=100-in.soma-sub.soma',
  );
  expect(inputOf({ input: { spec: { current_params: { silence_duration: null } } } }).name).toBe(
    'traub1-steady.silence_duration=none-in.soma-sub.soma',
  );
  // 種類が基準と違えば値を全部書く
  expect(inputOf({ input: { spec: { current_type: 'random&kistler' } }, sweep: { sigma: [10] } }).name).toBe(
    'traub1-kistler.duration=300.silence_duration=10-in.soma-sub.soma',
  );
  // 学習の系列は fit. を頭に付け、学習器の基準の電流から変えた値を持つ
  const plan = EXPERIMENTS.find(e => e.id === 'all-groupings-1comp')!;
  expect(Object.keys(plan.series)[0]).toBe('fit.traub19-train-in.soma-sub.soma');
});

test('resolved/ holds exactly the spec.json files the declarations send, so a change to them shows in the diff', () => {
  expect(stale(), 'resolved/ が宣言と違う（bun local/resolve.ts write で書き直す）').toEqual([]);
});
