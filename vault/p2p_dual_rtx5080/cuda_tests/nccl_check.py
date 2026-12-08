# nccl_check: correctness + bandwidth of NCCL collectives across the 2 GPUs (one process per GPU).
import os, sys, time, torch, torch.distributed as dist, torch.multiprocessing as mp
def run(rank, world, secs):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    bad = 0; it = 0; t0 = time.time(); moved = 0
    sizes = [1, 1000, 1 << 16, 1 << 20, 1 << 24, 1 << 26]  # elements (fp32 / int64)
    while time.time() - t0 < secs:
        for n in sizes:
            g = torch.Generator(device=f"cuda:{rank}").manual_seed(it * 7 + n)
            # all_reduce on integers (exact): each rank holds rank+1+pattern
            base = torch.arange(n, device="cuda", dtype=torch.int64) % 1000003
            x = base * (rank + 1); dist.all_reduce(x)
            bad += int((x != base * 3).sum())
            # broadcast from each root
            for root in range(world):
                y = (base + 17 * root) if rank == root else torch.zeros(n, dtype=torch.int64, device="cuda")
                dist.broadcast(y, root); bad += int((y != base + 17 * root).sum())
            # all_gather
            z = [torch.empty(n, dtype=torch.int64, device="cuda") for _ in range(world)]
            dist.all_gather(z, base + rank); bad += sum(int((z[r] != base + r).sum()) for r in range(world))
            # send/recv both directions
            if rank == 0:
                dist.send(base + 5, 1); r_ = torch.empty_like(base); dist.recv(r_, 1); bad += int((r_ != base + 9).sum())
            else:
                r_ = torch.empty_like(base); dist.recv(r_, 0); bad += int((r_ != base + 5).sum()); dist.send(base + 9, 0)
            moved += n * 8 * 6
        it += 1
    # bandwidth: all_reduce 256 MiB fp32
    a = torch.ones(64 << 20, device="cuda"); torch.cuda.synchronize(); dist.barrier()
    t = time.time(); reps = 10
    for _ in range(reps): dist.all_reduce(a)
    torch.cuda.synchronize(); dt = (time.time() - t) / reps
    busbw = a.numel() * 4 / dt / 1e9  # for 2 ranks: busbw = algbw * 2*(n-1)/n = algbw
    if rank == 0:
        print(f"NCCL rounds={it} bad={bad} | all_reduce 256MiB: {dt*1e3:.1f} ms, busbw {busbw:.2f} GB/s", flush=True)
    else:
        print(f"rank1 bad={bad}", flush=True)
    dist.destroy_process_group()
if __name__ == "__main__":
    mp.spawn(run, args=(2, float(sys.argv[1]) if len(sys.argv) > 1 else 20), nprocs=2)
