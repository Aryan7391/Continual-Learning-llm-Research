# ===== CELL 1: path patching tools (run after your fresh-test cells) =====
def rank(p):                      # order inside the model: heads of a layer run before its MLP
    return (p[1], p[0] == "mlp")

def label(p):
    return "answer" if p == "out" else f"MLP{p[1]}" if p[0] == "mlp" else f"{p[1]}.{p[2]}"

def write_of(cache, p):           # what a part adds to the residual stream (last word)
    kind, l, h = p
    if kind == "mlp":
        return cache[f"blocks.{l}.hook_mlp_out"]
    return cache[f"blocks.{l}.attn.hook_z"][h] @ model.W_O[l, h]

def add_at_last(delta):
    def fn(x, hook):
        x[:, -1] += delta
        return x
    return fn

def link(d, sender, receiver):    # % of the answer recovered through sender -> receiver only
    vals = []
    for (t1, t2, i1, i2), (c1, c2) in zip(data[d], caches[d]):
        delta = write_of(c1, sender) - write_of(c2, sender)
        clean, twin = score(t1, i1, i2), score(t2, i1, i2)
        if receiver == "out":
            new = score(t2, i1, i2, [(f"blocks.{L-1}.hook_resid_post", add_at_last(delta))])
        else:
            kind, l, h = receiver
            inp = f"blocks.{l}.hook_resid_mid" if kind == "mlp" else f"blocks.{l}.hook_resid_pre"
            out = f"blocks.{l}.hook_mlp_out" if kind == "mlp" else f"blocks.{l}.attn.hook_z"
            got = {}
            def grab(x, hook):
                got["v"] = x[:, -1].clone()
                return x
            # step 1: only the receiver hears the sender's news
            with torch.no_grad():
                model.run_with_hooks(t2, fwd_hooks=[(inp, add_at_last(delta)), (out, grab)])
            # step 2: normal twin run, with just the receiver's new output
            def put(x, hook, h=h):
                if h is None:
                    x[:, -1] = got["v"]
                else:
                    x[:, -1, h] = got["v"][:, h]
                return x
            new = score(t2, i1, i2, [(out, put)])
        vals.append((new - twin) / (clean - twin))
    return 100 * sum(vals) / len(vals)

# sanity check: sending an MLP's full normal input must give its normal output
t1, t2 = data["maths"][0][:2]
with torch.no_grad():
    _, a = model.run_with_cache(t1)
    _, b = model.run_with_cache(t2)
n = "blocks.20.hook_resid_mid"
got = {}
def grab(x, hook):
    got["v"] = x[:, -1].clone()
    return x
with torch.no_grad():
    model.run_with_hooks(t2, fwd_hooks=[(n, add_at_last(a[n][0, -1] - b[n][0, -1])),
                                        ("blocks.20.hook_mlp_out", grab)])
err = (got["v"] - a["blocks.20.hook_mlp_out"][:, -1]).abs().max().item()
print("sanity error (should be close to 0):", round(err, 4))


# ===== CELL 2: find the links, print and plot (takes a while) =====
import matplotlib.pyplot as plt
LINK = 5   # pass mark, fixed before running: a link is real if it recovers 5% or more

def all_links(d, parts):
    parts = sorted(parts, key=rank)
    return {(s, r): link(d, s, r)
            for s in parts for r in parts + ["out"]
            if r == "out" or rank(s) < rank(r)}

fig, axes = plt.subplots(1, len(PARTS), figsize=(15, 6))
for ax, (d, parts) in zip(axes, PARTS.items()):
    res = all_links(d, parts)
    rand = all_links(d, random_like(parts, random.Random(0)))
    print(f"\n=== {d} ===")
    for (s, r), v in sorted(res.items(), key=lambda x: -x[1]):
        if v >= LINK:
            print(f"  {label(s):6} -> {label(r):6} {v:5.0f}%")
    print(f"  our links >= {LINK}%: {sum(v >= LINK for v in res.values())} of {len(res)}")
    print(f"  random parts >= {LINK}%: {sum(v >= LINK for v in rand.values())} of {len(rand)}"
          f" (strongest {max(rand.values()):.0f}%)")

    ps = sorted(parts, key=rank)
    cols = ps + ["out"]
    grid = torch.full((len(ps), len(cols)), float("nan"))
    for (s, r), v in res.items():
        grid[ps.index(s), cols.index(r)] = v
    im = ax.imshow(grid.numpy(), cmap="Blues", vmin=0)
    ax.set_xticks(range(len(cols)), [label(p) for p in cols], rotation=90)
    ax.set_yticks(range(len(ps)), [label(p) for p in ps])
    ax.set_xlabel("receiver"); ax.set_ylabel("sender"); ax.set_title(d)
    for (s, r), v in res.items():
        ax.text(cols.index(r), ps.index(s), f"{v:.0f}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.6 * max(res.values()) else "black")
    fig.colorbar(im, ax=ax, shrink=0.7, label="% recovered")
plt.tight_layout()
plt.savefig("/kaggle/working/path_patching.png", dpi=200)
plt.show()
