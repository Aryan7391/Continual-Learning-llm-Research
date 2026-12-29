import random, torch, matplotlib.pyplot as plt

sets = {"names": use, "maths": math_good, "logic": logic_good,
        "grammar": grammar_good, "facts": facts_good}

# every prompt with its right and wrong answer
items = {}
for d, pairs in sets.items():
    items[d] = []
    for _, p1, a1, p2, a2 in pairs:
        i1, i2 = model.to_single_token(a1), model.to_single_token(a2)
        items[d].append((model.to_tokens(p1, prepend_bos=False), i1, i2))
        items[d].append((model.to_tokens(p2, prepend_bos=False), i2, i1))

# average output of each part at the last word, over all prompts
keep = lambda n: n.endswith("hook_z") or n.endswith("hook_mlp_out")
total, count = {}, 0
for d in items:
    for t, _, _ in items[d]:
        with torch.no_grad():
            _, cache = model.run_with_cache(t, names_filter=keep)
        for n in cache:
            total[n] = total.get(n, 0) + cache[n][0, -1]
        count += 1
mean = {n: v / count for n, v in total.items()}

def hook_for(part):
    kind, l, h = part
    if kind == "mlp":
        name = f"blocks.{l}.hook_mlp_out"
        def fn(x, hook):
            x[:, -1] = mean[name]
            return x
    else:
        name = f"blocks.{l}.attn.hook_z"
        def fn(x, hook):
            x[:, -1, h] = mean[name][h]
            return x
    return (name, fn)

def test(parts):
    hooks = [hook_for(p) for p in parts]
    res = {}
    for d in items:
        right, score = 0, 0.0
        for t, good, bad in items[d]:
            with torch.no_grad():
                lg = model.run_with_hooks(t, fwd_hooks=hooks)[0, -1]
            diff = (lg[good] - lg[bad]).item()
            right += diff > 0
            score += diff
        res[d] = (right, len(items[d]), score / len(items[d]))
    return res

head = lambda l, h: ("head", l, h)
mlp = lambda l: ("mlp", l, None)
tests = {
    "head 20.9": [head(20, 9)],
    "names: 20.9 + 14.3": [head(20, 9), head(14, 3)],
    "head 16.8": [head(16, 8)],
    "maths: 16.8 + 16.7": [head(16, 8), head(16, 7)],
    "MLP 20": [mlp(20)],
    "MLP 16": [mlp(16)],
    "head 19.4": [head(19, 4)],
    "facts: 21.6 + 21.1": [head(21, 6), head(21, 1)],
}

base = test([])
rows = {name: test(parts) for name, parts in tests.items()}

# control: 5 random heads we did not pick
used = {p for ps in tests.values() for p in ps}
pool = [head(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)
        if head(l, h) not in used]
rand = [test([p]) for p in random.Random(0).sample(pool, 5)]
rows["random head (avg of 5)"] = {
    d: (sum(r[d][0] for r in rand) / 5, base[d][1], sum(r[d][2] for r in rand) / 5)
    for d in items}

doms = list(items)
print("Cells show: correct answers, then % of the normal score that is left\n")
print(f"{'muted':24}" + "".join(f"{d:>15}" for d in doms))
grid = []
for name, r in [("nothing", base)] + list(rows.items()):
    line, vals = f"{name:24}", []
    for d in doms:
        right, n, s = r[d]
        kept = 100 * s / base[d][2]
        vals.append(kept)
        cell = f"{right:g}/{n} {kept:4.0f}%"
        line += f"{cell:>15}"
    grid.append((name, vals))
    print(line)

fig, ax = plt.subplots(figsize=(8, 6))
data = torch.tensor([v for _, v in grid])
im = ax.imshow(data.numpy(), cmap="RdYlGn", vmin=0, vmax=120, aspect="auto")
ax.set_xticks(range(len(doms)), doms)
ax.set_yticks(range(len(grid)), [n for n, _ in grid])
for i, (_, v) in enumerate(grid):
    for j, x in enumerate(v):
        ax.text(j, i, f"{x:.0f}%", ha="center", va="center")
ax.set_title("Score left after muting (red = broke)")
fig.colorbar(im, label="% of normal score")
fig.savefig("/content/drive/MyDrive/switch_off.png", dpi=200, bbox_inches="tight")
plt.show()
