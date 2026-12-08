# torch_xdev: cross-GPU tensor copies in PyTorch, which ones come back correct when peer READS are broken?
import torch
print("can_device_access_peer 0->1:", torch.cuda.can_device_access_peer(0, 1))
x = torch.arange(1 << 22, device="cuda:0", dtype=torch.float32).reshape(2048, 2048)
cases = {
  "contiguous .to(cuda:1)":            lambda: x.to("cuda:1"),
  "transposed (non-contig) .to(cuda:1)": lambda: x.t().to("cuda:1"),
  "dtype change .to(cuda:1, half)":    lambda: x.to("cuda:1", dtype=torch.float16),
  "slice [:, ::2] .to(cuda:1)":        lambda: x[:, ::2].to("cuda:1"),
  "copy_ into cuda:1 buffer (contig)": lambda: torch.empty_like(x, device="cuda:1").copy_(x),
  "copy_ into cuda:1 transposed view": lambda: torch.empty(2048, 2048, device="cuda:1").t().copy_(x.t()),
}
ref = {k: f().cpu() for k, f in [(k, (lambda f=f: f().to("cpu"))) for k, f in cases.items()]} if False else None
for name, f in cases.items():
    y = f(); torch.cuda.synchronize()
    want = {"contiguous .to(cuda:1)": x, "transposed (non-contig) .to(cuda:1)": x.t(), "dtype change .to(cuda:1, half)": x.half(),
            "slice [:, ::2] .to(cuda:1)": x[:, ::2], "copy_ into cuda:1 buffer (contig)": x, "copy_ into cuda:1 transposed view": x.t()}[name]
    ok = torch.equal(y.cpu(), want.cpu())
    print(f"  {name:40s} {'ok' if ok else 'WRONG'}")
