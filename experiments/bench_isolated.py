#!/usr/bin/env python3
"""Single-process isolated benchmark for one (backend, seq_len) combination."""
import sys, time, gc, argparse
sys.path.insert(0, '/home/sunwenhao/accesm/esm')
sys.path.insert(0, '/home/sunwenhao/accesm')
import torch, esm, numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['eager','compile','accesm','accesm+compile'])
    p.add_argument('--seq-len', type=int)
    p.add_argument('--threads', type=int, default=20)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--repeats', type=int, default=10)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()

    bc = alphabet.get_batch_converter()
    aa = 'ACDEFGHIKLMNPQRSTVWY'
    seq = ''.join(aa[i%20] for i in range(args.seq_len - 2))
    _, _, tokens = bc([('t', seq)])

    if args.backend in ('accesm', 'accesm+compile'):
        import accesm_patch
        accesm_patch.patch_esm2(verbose=False)

    if args.backend in ('compile', 'accesm+compile'):
        model = torch.compile(model, backend="inductor", mode="max-autotune")
        with torch.no_grad(): model(tokens)  # compile

    for _ in range(args.warmup):
        with torch.no_grad(): model(tokens)

    ts = []
    for _ in range(args.repeats):
        gc.collect()
        t0 = time.perf_counter()
        with torch.no_grad(): model(tokens)
        ts.append((time.perf_counter()-t0)*1000)

    med = np.median(ts)
    p5 = np.percentile(ts, 5)
    p95 = np.percentile(ts, 95)
    print(f"{args.backend}\t{args.seq_len}\t{med:.1f}\t{p5:.1f}\t{p95:.1f}")

if __name__ == '__main__':
    main()
