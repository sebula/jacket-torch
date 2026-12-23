import torch, triton, triton.language as tl, time
from triton.language.extra import libdevice
bad = []
def ck(n, a, b, tol=1e-4):
    ok = torch.allclose(a.float().cpu(), b.float().cpu(), rtol=tol, atol=tol); print(("ok   " if ok else "WRONG"), n, flush=True); ok or bad.append(n)
@triton.jit
def add(x, y, o, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < n
    tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)
@triton.jit
def rowsum(x, o, C, B: tl.constexpr):
    p = tl.program_id(0); i = tl.arange(0, B); v = tl.load(x + p * C + i, mask=i < C, other=0.0); tl.store(o + p, tl.sum(tl.sqrt(tl.abs(v)), axis=0))
@triton.jit
def matmul(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TF: tl.constexpr):
    om = tl.program_id(0) * BM + tl.arange(0, BM); on = tl.program_id(1) * BN + tl.arange(0, BN); ok = tl.arange(0, BK); acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = k * BK + ok
        acc = tl.dot(tl.load(a + om[:, None] * K + kk[None, :], mask=(om[:, None] < M) & (kk[None, :] < K), other=0.0), tl.load(b + kk[:, None] * N + on[None, :], mask=(kk[:, None] < K) & (on[None, :] < N), other=0.0), acc, allow_tf32=TF)
    tl.store(c + om[:, None] * N + on[None, :], acc.to(c.dtype.element_ty), mask=(om[:, None] < M) & (on[None, :] < N))
@triton.jit
def func(x, o, n, op: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < n; v = tl.load(x + i, mask=m, other=1.0)
    if op == "exp": r = tl.exp(v)
    elif op == "log": r = tl.log(v)
    elif op == "sin": r = tl.sin(v)
    elif op == "tanh": r = libdevice.tanh(v)
    elif op == "rsqrt": r = tl.rsqrt(v)
    tl.store(o + i, r, mask=m)
t0 = time.time()
for dt in (torch.float32, torch.float16, torch.int32, torch.float64, torch.int64):
    x = (torch.randn(100003, device="cuda") * 100).to(dt); y = (torch.randn(100003, device="cuda") * 100).to(dt); o = torch.empty_like(x); add[(triton.cdiv(x.numel(), 1024),)](x, y, o, x.numel(), 1024); ck(f"add {dt}", o, x + y)
print("first kernels: %.1f s" % (time.time() - t0))
x = torch.randn(300, 1000, device="cuda"); o = torch.empty(300, device="cuda"); rowsum[(300,)](x, o, 1000, 1024); ck("row sum", o, x.abs().sqrt().sum(1), 1e-3)
for dt in (torch.float32, torch.float16, torch.bfloat16):
    a = torch.randn(500, 300, device="cuda", dtype=dt); b = torch.randn(300, 400, device="cuda", dtype=dt); c = torch.empty(500, 400, device="cuda", dtype=torch.float32)
    matmul[(triton.cdiv(500, 64), triton.cdiv(400, 64))](a, b, c, 500, 400, 300, 64, 64, 32, False); ck(f"matmul {dt}", c, a.float() @ b.float(), 5e-2 if dt != torch.float32 else 1e-3)
    if dt == torch.float32: matmul[(triton.cdiv(500, 64), triton.cdiv(400, 64))](a, b, c, 500, 400, 300, 64, 64, 32, True); ck('matmul tf32', c, a @ b, 5e-2); print('      largest tf32 difference', (c - a @ b).abs().max().item())
x = torch.rand(5000, device="cuda") + .1
for op in ("exp", "rsqrt", "log", "sin", "tanh"):
    try: o = torch.empty_like(x); func[(5,)](x, o, 5000, op, 1024); ck(op, o, x.rsqrt() if op == "rsqrt" else getattr(torch, op)(x), 1e-3)
    except Exception as e: print("ERROR", op, str(e).strip().replace("\n"," | ")[:400], flush=True); bad.append(op)
print("wrong:", bad)
