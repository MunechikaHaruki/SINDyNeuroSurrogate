import { expect, test } from 'bun:test';
import { ncuColumns, summaryOf } from './summary.ts';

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
