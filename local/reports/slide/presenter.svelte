<!-- スライドの表紙の発表者（研究室、学年、氏名）。情報は置いた画面が渡す（../../lib/app/cover.ts）ので、原稿には書かない。渡されなければ何も出さない。 -->
<script lang="ts">
  import { cover } from '../../lib/app/cover.ts';

  const presenter = cover();
</script>

{#if presenter}<p>{presenter.lab}<br />{presenter.grade}　{presenter.author}</p>{/if}
