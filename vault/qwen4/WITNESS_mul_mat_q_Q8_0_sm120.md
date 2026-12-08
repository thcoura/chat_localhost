# Intermittent MMU fault in llama.cpp `mul_mat_q<Q8_0,128>` on sm_120 (RTX 5080): wrong address from an integer multiply with an embedded constant

An integer multiply-add with an embedded constant produced a wrong address in 2 of the 8 warps of one block, while
the other 6 warps, running the same code on the same SM with the same arguments, produced the right one. The
resulting load faulted. It happens about once in 10 long runs, and runs that do not fault give bit-identical output.
Three core dumps from three processes agree: same block, same SM, same loop position, same wrong value, and the
two faulting warps are always four apart in `threadIdx.y`.

## Environment

- 2x RTX 5080 (GB203, sm_120). All four faults were on the same GPU, in GPC 4.
- Driver 620.70.10 (open kernel modules), CUDA 13.5 (nvcc V13.5.37), Linux 7.0.
- llama.cpp at upstream `1579b0254` (2026-12-04) plus private multi-GPU changes. The Q8_0 path of `mul_mat_q` is
  unmodified upstream code. Release build, `-O3`, `--generate-code=arch=compute_120a,code=[compute_120a,sm_120a]`.
- Workload: a 977K-token prompt, `-ub 512`, flash attention and CUDA graphs on, about 135 s per run. The faulting
  matmul is dense: Q8_0 weights of 260 rows x 8192 values against 512 tokens.
- GPU clock offsets were active (core +350 MHz, memory +2500 MHz, 400 W power limit). Not yet repeated at stock clocks.

## Symptom

4 faults in 36 runs. The host sees `CUDA error: an illegal memory access was encountered` at the next stream
synchronize. Kernel log of each fault:

```
Xid 31: MMU Fault: ENGINE GRAPHICS GPC4 GPCCLIENT_T1_0 faulted @ 0x755b_2f804000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ
Xid 13: Graphics SM Warp Exception on (GPC 4, TPC 0, SM 0): MMU Fault
Xid 13: Graphics SM Global Exception on (GPC 4, TPC 0, SM 0): Multiple Warp Errors
```

The third and fourth faults logged the same two Xid 13 lines, again on GPC 4, TPC 0, SM 0.

## GPU core dumps of the second, third and fourth faults

`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, read with `cuda-gdb` (`target cudacore`).

```
CUDA Exception: Warp MMU Fault
mul_mat_q<(ggml_type)8, 128, true, (ggml_prec)30, false, false>  <<<(84,1,1),(32,8,1)>>>   device 0, sm 8, block (48,0,0)
```

The faulting instruction is a 16-bit load from a Q8_0 block. Its address is the block index times 34
(`sizeof(block_q8_0)`) plus the weight base held in `R240:R241`:

```
<+8240>  IMAD R43, R25, 0x22, RZ
<+8320>  IMAD.WIDE.U32 R38, R24, 0x22, R240
<+8432>  IADD R39, R39, R43
<+9072>  LDG.E.U16.CONSTANT R38, desc[UR8][R38.64]      <-- error PC
```

The inputs of the index are intact in the dump: block offset 32992, row stride 256 blocks, base
`0x78a8_f6f6bb00`. The index is `32992 + 256 * row`, so the correct address for row 0 is `0x78a8_f707d8c0`.
The high word actually held in `R39` equals the high word of `(index << 25) + base` in every case:

| warp | row | index | high word of `(index << 25) + base` | `R39` in the dump | correct |
|---|---|---|---|---|---|
| 0 | 0 | 32992 | `0x79aa` | `0x79aa` | `0x78a8` |
| 0 | 1 | 33248 | `0x79ac` | `0x79ac` | `0x78a8` |
| 0 | 2 | 33504 | `0x79ae` | `0x79ae` | `0x78a8` |
| 0 | 3 | 33760 | `0x79b0` | `0x79b0` | `0x78a8` |
| 4 | 16 | 37088 | `0x79ca` | `0x79ca` | `0x78a8` |

That is the product with the constant `0x02000022` instead of `0x22` (bit 25 set). The low word is not
recoverable, because the load overwrote `R38`.

State of the 8 warps of the block, all stopped just after the error PC:

| warp | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| `R39` | `0x79aa` | `0x78a8` | `0x78a8` | `0x78a8` | `0x79ca` | `0x78a8` | `0x78a8` | `0x78a8` |
| load | faulted | ok | ok | ok | faulted | ok | ok | ok |

In the faulting warps themselves, three sibling pointers built by the same instruction form from the same base register
(`IMAD.WIDE.U32 Rn, Rn, 0x22, R240` for other rows) are correct, for example `0x78a8_f71498c0` for row 96.

The dumps of the third and fourth faults (other processes, 512,000 and 610,304 tokens into the prompt) repeat it:
same error PC, block (48,0,0) on sm 8, the same block offset 32992 (second row tile, last k-chunk of the row), and
`R39` equal to the base high word plus the high part of `index << 25`:

| fault | base high word | faulting warps (`threadIdx.y`) | rows | `R39` in the dump | the other six warps |
|---|---|---|---|---|---|
| 2 | `0x78a8` | 0 and 4 | 0 and 16 | `0x79aa` (+`0x102`), `0x79ca` (+`0x122`) | `0x78a8` |
| 3 | `0x730f` | 0 and 4 | 0 and 16 | `0x7411` (+`0x102`), `0x7431` (+`0x122`) | `0x730f` |
| 4 | `0x7607` | 3 and 7 | 12 and 28 | `0x7721` (+`0x11a`), `0x7741` (+`0x13a`) | `0x7607` |

`0x11a` and `0x13a` are what `index << 25` gives for rows 12 and 28. The faulting pair is always two warps whose
`threadIdx.y` differ by 4, and it is not always the same pair.

## What this shows

- The address computation is wrong, not the access. `R39` already holds the wrong high word and the load does not
  write `R39`.
- The register operands are right. The base is intact and yields correct siblings in the same warp, and the parts
  of the index are intact and consistent.
- A stale index does not explain it. Any 32-bit index times 34 moves the high word by at most 33, and the observed
  deviation is 258 or more.
- The same instruction gave the right result in 6 of the 8 warps of the block, so the kernel's code does not
  produce this value.
- Where it happens is fixed (block 48 of 84 on sm 8, one loop position, two warps four apart). When it happens is
  not: the same matmul runs about a thousand times per second per GPU without faulting.

The root cause is not established. The dump does not separate assembler scheduling for sm_120 from marginal
execution in the SM: block 48 ran on sm 8 every time, so a fixed position in the kernel and a fixed SM cannot be
told apart. `R24` and `R43` were overwritten after the computation, so the index was reconstructed from its inputs.
The kernel alone does not reproduce it: 26 million executions of the same matmul shape in a loop, on one GPU and on
both at once, gave no fault and no result difference.

## Same pattern reported elsewhere

- llama.cpp issue 24399: RTX 5090 Laptop, driver 595.71.05, CUDA 13.3. Intermittent `Warp MMU Fault` and
  `Warp Out of range Address` in the same kernel, `mul_mat_q<Q8_0,128>`, at `STS [R18+0x2600]`.
- llama.cpp issue 24398, same machine: `flash_attn_ext_f16`, `Warp Misaligned Register` at `IADD.64 R4, R176, 0x6300`.

In all three cases an integer instruction with an embedded constant yields a wrong address, intermittently.
