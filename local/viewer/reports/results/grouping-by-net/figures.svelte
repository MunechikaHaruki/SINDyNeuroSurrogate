<!-- svx の report grouping-by-net（../grouping-by-net.svx）が置く図。実験 limits-by-net の、群分け h+n+c と h+n を細胞の形ごとに並べる。
  name で図を選ぶ：gamma（形 × モデルの Γ の表）、voltage（形 1 つの膜電位を、群分けごとに元のモデルと重ねる。形は shape）。 -->
<script lang="ts">
  import type { InputsReply } from '../../../../../shared/api/inputs.ts';
  import { ask } from '../../../lib/app/api.ts';
  import { responseChart } from '../../../lib/draw/charts.ts';
  import { plot } from '../../../lib/draw/plot.ts';

  /** name は図の名前、shape は voltage で描く形（SHAPES の title）。 */
  let { name, shape = '' }: { name: 'gamma' | 'voltage'; shape?: string } = $props();

  const EXPERIMENT = 'limits-by-net';
  const KISTLER = 'kistler.duration=2000.mean=0.seed=0.sigma=20.silence_duration=10';
  const NA_DR = 'c05+c07+soma+c09+c11';
  /** 細胞の形（宣言の順）。 */
  const SHAPES = [
    { title: 'soma だけ', input: `traub19.soma-${KISTLER}-in.soma-sub.soma` },
    { title: 'c07 だけ', input: `traub19.c07-${KISTLER}-in.c07-sub.c07` },
    { title: 'c09 だけ', input: `traub19.c09-${KISTLER}-in.c09-sub.c09` },
    { title: 'c07 + soma', input: `traub19.c07+soma-${KISTLER}-in.soma-sub.c07+soma` },
    { title: 'soma + c09', input: `traub19.soma+c09-${KISTLER}-in.soma-sub.soma+c09` },
    { title: '7 区画（c05〜c11）', input: `traub19.c05+c06+c07+soma+c09+c10+c11-${KISTLER}-in.soma-sub.${NA_DR}` },
    { title: '19 区画全部', input: `traub19-${KISTLER}-in.soma-sub.${NA_DR}` },
  ];
  /** 表の列（群分け × 仕方）と呼び名。 */
  const MODELS = [
    { model: 'kam.h+n+c', label: 'KAM h+n+c' },
    { model: 'kam.h+n', label: 'KAM h+n' },
    { model: 'pca-sindy.h+n+c', label: 'PCA+SINDy h+n+c' },
    { model: 'pca-sindy.h+n', label: 'PCA+SINDy h+n' },
  ];
  /** 膜電位を描く範囲 [ms]（Γ は 2000 ms 全体）。 */
  const WINDOW: [number, number] = [0, 520];

  const shown = $derived(name === 'gamma' ? SHAPES : SHAPES.filter(s => s.title === shape));
  let replies = $state.raw<InputsReply[] | string>();
  $effect(() => {
    const models = MODELS.map(m => m.model);
    const window = name === 'voltage' ? WINDOW : undefined;
    const waves = name === 'voltage';
    Promise.all(shown.map(s => ask('inputs', { experiment: EXPERIMENT, input: s.input, models, window, waves }))).then(
      r => (replies = r),
      e => (replies = String(e)),
    );
  });

  /** 形 1 つ・モデル 1 つのマス：Γ と、比べる区画で 0 mV を上に越えた数（元 → モデル）。 */
  function cell(r: InputsReply, model: string): { gamma: string; count: string } {
    const c = r.crossings[model]?.[0];
    if (!c) return { gamma: '', count: '' };
    if (c.diverged) return { gamma: '発散', count: '' };
    return { gamma: c.gamma ? c.gamma.value.toFixed(2) : '—', count: `${c.count[0]} → ${c.count[1]}` };
  }

  /** 群分け grouping の KAM と PCA+SINDy を、元のモデルと重ねた膜電位。 */
  function voltage(r: InputsReply, grouping: string, width: number): Element {
    const keep = [`kam.${grouping}`, `pca-sindy.${grouping}`];
    const traces = [];
    for (const v of r.points[0].voltages) {
      if (v.model !== null && !keep.includes(v.model)) continue;
      const label = v.model === null ? '元のモデル' : v.model.startsWith('kam') ? 'KAM' : 'PCA+SINDy';
      traces.push({ label, points: v.points, dashed: v.model !== null });
    }
    return responseChart({ width, height: 170 }, { traces, labels: ['元のモデル', 'KAM', 'PCA+SINDy'], xDomain: WINDOW, xLabel: '時間 (ms)', yLabel: 'V (mV)' });
  }
</script>

{#if typeof replies === 'string'}
  <p>（図を読めない：{replies}）</p>
{:else if !replies}
  <p>（図を読んでいる）</p>
{:else if name === 'gamma'}
  <table>
    <thead>
      <tr><th>細胞の形</th>{#each MODELS as m (m.model)}<th>{m.label}</th>{/each}</tr>
    </thead>
    <tbody>
      {#each shown as s, i (s.input)}
        <tr>
          <td>{s.title}</td>
          {#each MODELS as m (m.model)}
            {@const c = cell(replies[i], m.model)}
            <td>{c.gamma}<br /><small>{c.count}</small></td>
          {/each}
        </tr>
      {/each}
    </tbody>
  </table>
{:else}
  {@const r = replies[0]}
  <div class="columns">
    {#each ['h+n+c', 'h+n'] as grouping (grouping)}
      <figure>
        <div {@attach plot(size => voltage(r, grouping, size.width))}></div>
        <figcaption>{grouping}</figcaption>
      </figure>
    {/each}
  </div>
{/if}
