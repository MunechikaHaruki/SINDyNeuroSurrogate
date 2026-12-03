import { expect, test } from 'bun:test';
import { ncuColumns, perCellOf, sectionColumns, summaryOf } from './summary.ts';

const NCU = `==PROF== Connected to process 1
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","step_comp00","l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum","byte","94,208"
"0","step_comp00","l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum","byte","0"
"1","step_comp01","l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum","byte","1,000"
"1","step_comp01","l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum","byte","8"
`;

test('ncu.csv keeps only the kernel, metric and value columns, skipping the profiler lines', () => {
  expect(ncuColumns(NCU)[0]).toEqual({
    kernel: 'step_comp00',
    metric: 'l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum',
    value: 94208,
  });
  expect(ncuColumns(NCU)).toHaveLength(4);
});

test('the summary picks the ncu bytes of one step, null when ncu did not run', () => {
  const row = summaryOf(1024, NCU);
  expect(row.storeBytes).toBe(95208);
  expect(row.spillBytes).toBe(8);
  expect(summaryOf(1024, null).storeBytes).toBeNull();
});

const CUOBJDUMP = `64bit elf: type=2, abi=7, sm=89, toolkit=129, flags = 0x590559
Sections:
Index Offset   Size ES Align                      Type    Flags Link     Info Name
    a    6f0    168  0  4                     PROGBITS       42    0        c .nv.constant2.step_comp00
    b    858    230  0  4                     PROGBITS       42    0        c .nv.constant0.step_comp00
    c    b00   7d80  0 80                     PROGBITS        6    3 66000008 .text.step_comp00

.section .symtab
 0x1               0               0      0x3        0    0xc     .text.step_comp00
`;

test('the kernel code and constants come from the section table of cuobjdump, in hex', () => {
  expect(sectionColumns(CUOBJDUMP)).toEqual([
    { name: '.nv.constant2.step_comp00', bytes: 0x168 },
    { name: '.text.step_comp00', bytes: 0x7d80 },
  ]);
  const row = summaryOf(1024, null, CUOBJDUMP);
  expect(row.codeBytes).toBe(32128);
  expect(row.constBytes).toBe(360);
});

test('the VRAM per cell splits into what each cell writes and the shared kernel spread over the cells', () => {
  // test-gpu の 1024 細胞で測った値（元のモデル：書き込み 94208 B、コード 32128 B、定数 360 B）
  expect(perCellOf(1024, 94208, 32128, 360)).toEqual({ state: 92, kernel: 32488 / 1024 });
  expect(perCellOf(1024, 94208, null, 360)).toBeNull();
});

test('the ncu and cuobjdump columns come only when the detail is asked', () => {
  expect(summaryOf(1024, NCU, CUOBJDUMP).ncu).toBeNull();
  expect(summaryOf(1024, NCU, CUOBJDUMP).sections).toBeNull();
  expect(summaryOf(1024, NCU, CUOBJDUMP, true).ncu).toHaveLength(4);
  expect(summaryOf(1024, NCU, CUOBJDUMP).perCell).toEqual({ state: 95208 / 1024, kernel: 32488 / 1024 });
});
