<!-- 修論のページ。組んだ PDF と、原稿（./thesis/ の Typst）を組み直すボタン。組むのは手元（./thesis/build.ts）で、置いた画面の口（../lib/app/thesis.ts）を通して頼む。組めなければ typst の誤りをそのまま出し、前の PDF を残す。 -->
<script lang="ts" module>
  import type { Page } from '../lib/app/report.ts';

  export const page: Page = { description: '修論。原稿（Typst）を組んだ PDF と、組み直すボタン' };
</script>

<script lang="ts">
  import { print, printed, type Printed } from '../lib/app/thesis.ts';

  let pdf = $state.raw<Printed>(null);
  let busy = $state(true);
  let error = $state('');

  /** 口に頼み、返った PDF に替える。 */
  async function load(request: () => Promise<Printed>): Promise<void> {
    busy = true;
    error = '';
    try {
      pdf = await request();
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    }
    busy = false;
  }
  void load(printed);

  const time = (at: number) => new Date(at).toLocaleString('ja-JP', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit' });
</script>

<div class="flex items-center gap-3 text-sm">
  <span class="text-subtle">{pdf ? `${time(pdf.at)} に組んだ` : busy ? '' : 'まだ組んでいない'}</span>
  <button type="button" disabled={busy} onclick={() => load(print)}>{busy ? '組んでいる' : '組む'}</button>
</div>
{#if error}<pre class="overflow-x-auto text-sm whitespace-pre-wrap text-rust" aria-live="polite">{error}</pre>{/if}
{#if pdf}<iframe src={`${pdf.url}?t=${pdf.at}`} title="修論の PDF" class="h-[calc(100vh-8rem)] w-full"></iframe>{/if}
