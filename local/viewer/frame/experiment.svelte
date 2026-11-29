<!-- 実験のページの枠。どの実験の頭にも置く：実験の説明（群のページ ../pages/<群>.svelte の experiments）と設定（束ねた元のモデル・群分け・仕方・系列の名前と、回し直しの目安）だけを描き、
  その下に群のページ（../pages/<群>.svelte）を置く。 -->
<script lang="ts" module>
  import type { Experiments, ExperimentView } from '../../../shared/api.ts';
  import type { Snippet } from 'svelte';
  import { marked } from 'marked';
  import Section from './section.svelte';

  /** 群のページ（../pages/<群>.svelte）が受け取るもの。実験（計算する機械が組んだ設定と組の状態。読み直すたびに入れ替わる）、run の数（増えたら読み直す）、比べ方の物差し。 */
  export type ExperimentProps = {
    view: ExperimentView;
    version: number;
    measures: Experiments['measures'];
  };

  /** 回し直しの目安の一文。まだ何も回していなければそう言う。 */
  function rerunText({ seconds, done, total }: ExperimentView['rerun']): string {
    if (done === 0) return `まだ回していない（run ${total} 本）`;
    const time = seconds < 90 ? `${Math.round(seconds)} 秒` : `${Math.round(seconds / 60)} 分`;
    return `約 ${time}（run ${done} / ${total} 本）`;
  }

  /** 設定に出す行。宣言の中身は各ページが持つので名前だけ。比べ方（物差しと GPU の実測）は実験群の答えが持つので出さない。 */
  const SETUP_ROWS = ['元のモデル', '群分け', '仕方', '系列'];
</script>

<script lang="ts">
  let { view, description, children }: { view: ExperimentView; description: string | undefined; children?: Snippet } = $props();
</script>

<header>
  <h2 class="!mt-0 font-mono">{view.id}</h2>
  {#if description}
    <p>{@html marked.parseInline(description)}</p>
  {:else}
    <p class="note">この実験の説明は pages/{view.group}.svelte の experiments にまだ無い。</p>
  {/if}
</header>
<Section id="setup" label="設定">
  <table>
    <tbody>
      {#each view.setup.filter(row => SETUP_ROWS.includes(row.label)) as row (row.label)}
        <tr>
          <th scope="row" class="pr-4 !text-left align-top whitespace-nowrap">{row.label}</th>
          <td
            >{#each row.items as item, i (item.name)}{#if i > 0}・{/if}{#if view.inputs.includes(item.name)}<span class="font-mono"><code>{item.name}</code></span>{:else}<code>{item.name}</code>{/if}{/each}</td
          >
        </tr>
      {/each}
      <tr>
        <th scope="row" class="pr-4 !text-left align-top whitespace-nowrap">回し直し</th>
        <td><small class="text-muted-foreground">{rerunText(view.rerun)}</small></td>
      </tr>
    </tbody>
  </table>
</Section>
{@render children?.()}
