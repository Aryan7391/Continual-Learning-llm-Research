# needs: all_res (from the sweeps), items and mean (from switch_off.py)
import random, torch, matplotlib.pyplot as plt

L, H = model.cfg.n_layers, model.cfg.n_heads
K = 8  # longest sequence to try

def name_of(p):
    return f"MLP {p[1]}" if p[0] == "mlp" else f"{p[1]}.{p[2]}"

def order(p):  # in a layer, heads run before the MLP
    return (p[1], p[0] == "mlp")

def hooks_for(parts, source):
    hooks = []
    for kind, l, h in parts:
        n = f"blocks.{l}.hook_mlp_out" if kind == "mlp" else f"blocks.{l}.attn.hook_z"
        def fn(x, hook, h=h):
            if h is None:
                x[:, -1] = source[hook.name][-1] if source[hook.name].dim() > 1 else source[hook.name]
            else:
                v = source[hook.name]
                x[:, -1, h] = v[-1, h] if v.dim() > 2 else v[h]
            return x
        hooks.append((n, fn))
    return hooks

keep_names = lambda n: n.endswith("hook_z") or n.endswith("hook_mlp_out")
caches = {}
for d, its in items.items():
    caches[d] = []
    for j in range(0, len(its), 2):
        with torch.no_grad():
            _, c = model.run_with_cache(its[j][0], names_filter=keep_names)
        caches[d].append({n: v[0] for n, v in c.items()})

def score(t, good, bad, hooks):
    with torch.no_grad():
        lg = model.run_with_hooks(t, fwd_hooks=hooks)[0, -1]
    return (lg[good] - lg[bad]).item()

def muted(d, parts):      # % of normal score left when these are muted
    hooks = hooks_for(parts, mean)
    base = sum(score(t, g, b, []) for t, g, b in items[d])
    return 100 * sum(score(t, g, b, hooks) for t, g, b in items[d]) / base

def recovered(d, parts):  # % brought back when these are copied into the twin
    total = 0
    for j, cache in enumerate(caches[d]):
        (t1, good, bad), (t2, _, _) = items[d][2*j], items[d][2*j+1]
        clean = score(t1, good, bad, [])
        twin = score(t2, good, bad, [])
        total += (score(t2, good, bad, hooks_for(parts, cache)) - twin) / (clean - twin)
    return 100 * total / len(caches[d])

def best_parts(d):
    heads = torch.stack([r["final"]["heads"] for r in all_res[d].values()]).mean(0)
    mlps = torch.stack([r["final"]["mlps"] for r in all_res[d].values()]).mean(0)
    found = [(heads[l, h].item(), ("head", l, h)) for l in range(L) for h in range(H)]
    found += [(mlps[l].item(), ("mlp", l, None)) for l in range(1, L)]
    return [p for s, p in sorted(found, key=lambda x: -x[0])[:K]]

def random_like(parts, rng):  # same number of heads and MLPs
    n_mlp = sum(p[0] == "mlp" for p in parts)
    heads = [("head", l, h) for l in range(L) for h in range(H) if ("head", l, h) not in parts]
    mlps = [("mlp", l, None) for l in range(1, L) if ("mlp", l, None) not in parts]
    return rng.sample(heads, len(parts) - n_mlp) + rng.sample(mlps, n_mlp)

curves = {}
for d in items:
    parts = best_parts(d)
    print(f"\n=== {d} ===")
    print("strongest first:", ", ".join(map(name_of, parts)))
    print("in layer order: ", " -> ".join(map(name_of, sorted(parts, key=order))))
    print(f"{'parts':>5} {'added':>8} {'recovered':>10} {'left if muted':>14}")
    curves[d] = ([], [])
    for k in range(1, K + 1):
        r, m = recovered(d, parts[:k]), muted(d, parts[:k])
        curves[d][0].append(r); curves[d][1].append(m)
        print(f"{k:>5} {name_of(parts[k-1]):>8} {r:>9.0f}% {m:>13.0f}%")
    rng = random.Random(0)
    rand = [random_like(parts, rng) for _ in range(5)]
    print(f"random {K} parts: recovered {sum(recovered(d, p) for p in rand)/5:.0f}%, "
          f"left if muted {sum(muted(d, p) for p in rand)/5:.0f}%")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for d, (r, m) in curves.items():
    axes[0].plot(range(1, K + 1), r, marker="o", label=d)
    axes[1].plot(range(1, K + 1), m, marker="o", label=d)
axes[0].set_title("Answer recovered by the sequence")
axes[1].set_title("Score left after muting the sequence")
for ax in axes:
    ax.set_xlabel("number of parts"); ax.set_ylabel("%"); ax.legend()
fig.savefig("/content/drive/MyDrive/sequence.png", dpi=200, bbox_inches="tight")
plt.show()
