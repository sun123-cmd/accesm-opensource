import sys, time, gc
sys.path.insert(0, '/home/sunwenhao/accesm/esm')
sys.path.insert(0, '/home/sunwenhao/accesm')
import torch, esm, numpy as np, accesm_patch

torch.set_num_threads(20)
model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model.eval()
bc = alphabet.get_batch_converter()
aa = 'ACDEFGHIKLMNPQRSTVWY'

def make_tokens(L):
    _, _, t = bc([('t', ''.join(aa[i%20] for i in range(L-2)))])
    return t

def bench(fn, tokens, warmup=5, repeats=12):
    for _ in range(warmup):
        with torch.no_grad(): fn(tokens)
    ts = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        with torch.no_grad(): fn(tokens)
        ts.append((time.perf_counter()-t0)*1000)
    return np.median(ts)

print('='*85)
print('ESM-2 650M v2 Best — End-to-End (33 layers, head_dim=64, FP32, BS=1, 20 threads)')
print('='*85)
print(f'{"T":>6s} {"Eager(ms)":>12s} {"AccESM(ms)":>12s} {"Speedup":>10s}')
print('-'*85)

for L in [128, 256, 512, 1024]:
    tokens = make_tokens(L)
    accesm_patch.unpatch_esm2(verbose=False)
    te = bench(lambda t: model(t), tokens)
    accesm_patch.patch_esm2(verbose=False)
    ta = bench(lambda t: model(t), tokens)
    accesm_patch.unpatch_esm2(verbose=False)
    print(f'{L:6d} {te:12.1f} {ta:12.1f} {te/ta:9.2f}x')

print('='*85)

# Fidelity check
accesm_patch.unpatch_esm2(verbose=False)
tokens = make_tokens(256)
with torch.no_grad():
    e1 = model(tokens, repr_layers=[33])['representations'][33].clone()
accesm_patch.patch_esm2(verbose=False)
with torch.no_grad():
    e2 = model(tokens, repr_layers=[33])['representations'][33]
cos = torch.nn.functional.cosine_similarity(e1.flatten(), e2.flatten(), dim=0)
print(f'Fidelity @ T=256: cos_sim = {cos.item():.6f}')