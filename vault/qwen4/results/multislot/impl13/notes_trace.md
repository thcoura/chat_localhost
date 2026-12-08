Trace numbers used in implementation13.md (results/multislot/full_nsys_t75g_G.sqlite, read only, 159 steps of 12.92 ms
under tracing, 12.33 ms without). Scripts in this folder.

gl.py / gl2.py / gl3.py (launch skew, item 1):
- GPU1 gaps > 200 us: 320, 949 us/step; launch call time inside them dev0 134 us/step, dev1 22 us/step.
- every gap ends with: dev0 cudaGraphLaunch, then dev1 cudaGraphLaunch (5.4 us mean between them).
- graph start skew dev1 - dev0 at each decode start: mean 32.6, median 26.7 us (gaps > 200 us); 31.9 / 27.2 (> 30 us, 491 starts, 3.1 per step).
- first all-reduce after a decode start: AR kernel start skew dev1 - dev0 mean 23.5, median 17.9 us; GPU0 waits there
  46.9 us/step (gaps > 200 us) and 73.6 us/step (all decode starts). That is the part of the skew on the critical path.
- all ARs: GPU0 waits 97.8 us/step, GPU1 waits 119.2 us/step (GPU0 is the slower device: graphs 10.55 vs 10.44 ms/step).
- first launch call of a decode, median (p90): target dev0 14.2 (23.3) us, dev1 11.4 (18.7); draft dev0 21.7-27.2, dev1 18.0.
  GPU0 starts 4.9-6.0 us after its call starts, GPU1 11.5 us after its own call starts.

gl4d.py (gaps > 30 us per decode that ends them):
- GPU0: before the target 451 us (1.03/step), before the draft 261 / 332 us (two graph execs, 0.51/step each), before the catch-up 64 / 66 us.
- GPU1: 523, 297 / 379, 98 / 105 us.
- host from the last sync > 5 us to the target launch: 81 us, 30 cudaMemcpyAsync (50 us of call time), 27 us CPU.
- host from the last sync > 5 us to the draft launch: 228-254 us, 32-39 stream syncs, 30 cudaMemcpyAsync (75 us), 127-147 us CPU.

upl.py (blocks of H2D input copies right before a launch, all inside the gaps): ~100 us per decode, 32 copies
(16 inputs x 2 devices) before the target, 26-30 before the draft; 171 + 27 us/step by the script's (rough) classification.
gl5.py: the same 16 inputs (16,16,144,65536,64,96,96,48,128,64,64,68,64,96,32,64 B) were uploaded before the target
launch in t68 too; DECODE_PREP moved only the pool-table copies (4/16 B pairs) into the prepare. The scheduler uploads
the host inputs of the meta split when the graph is computed (ggml_backend_sched_compute_splits, fast_async path).

smallgaps.py: gaps < 5 us between graphs and all-reduce kernels: GPU0 178/step, 331 us/step (G->AR 186, AR->G 140,
G->G 104 us); GPU1 177/step, 325 us/step.
