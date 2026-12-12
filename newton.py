"""Part 3.1 - Newton's second law. Fits F = m a + b for each run (accelerometer),
averages the three trials of each mass, compares with the scale and plots
x, v, a of one trial for Request 3."""

from common import *

CONFIGS = {
    "Cart": [3, 4, 5],
    "Cart + 250 g": [6, 7, 8],
    "Cart + 500 g": [9, 10, 11],
    "Cart + 750 g": [12, 13, 14],
}

SCALE = {
    "Cart": [
        236.02,
        236.03,
        236.01,
        236.01,
        236.00,
        236.00,
        236.01,
        236.01,
        236.02,
        236.01,
    ],
    "Cart + 250 g": [
        489.18,
        489.18,
        489.19,
        489.19,
        489.17,
        489.18,
        489.16,
        489.18,
        489.17,
        489.18,
    ],
    "Cart + 500 g": [
        742.91,
        742.90,
        742.91,
        742.90,
        742.89,
        742.89,
        742.90,
        742.88,
        742.88,
        742.89,
    ],
}
EXTRA_WEIGHT = [
    253.71,
    253.70,
    253.70,
    253.68,
    253.69,
    253.69,
    253.70,
    253.69,
    253.69,
    253.69,
]
RESOLUTION = 0.01


def force_acc(n):
    run = load(n)
    tf, f = column(run, "Force (N)")
    ta, a = column(run, "Acceleration - x")
    common_t = np.intersect1d(tf, ta)
    return a[np.isin(ta, common_t)], f[np.isin(tf, common_t)]


m_scale = {}
for k, v in SCALE.items():
    m_scale[k] = (np.mean(v), max(np.std(v, ddof=1) / np.sqrt(len(v)), RESOLUTION))
m5, s5 = m_scale["Cart + 500 g"]
m_scale["Cart + 750 g"] = (m5 + np.mean(EXTRA_WEIGHT), np.hypot(s5, RESOLUTION))

results = {}
for k, runs in CONFIGS.items():
    fits = [fit_line(*force_acc(n)) for n in runs]
    slopes = [f[0] for f in fits]
    mean, err = mean_err(slopes)
    err = max(err, np.mean([f[2] for f in fits]))
    results[k] = dict(slopes=slopes, m=mean, err=err, b=np.mean([f[1] for f in fits]))

rows = ["configuration,m1,m2,m3,m_newton,sigma,spread %,m_scale,diff g"]
for k, r in results.items():
    ms = m_scale[k][0] / 1000
    spread = np.std(r["slopes"], ddof=1) / r["m"] * 100
    rows.append(
        f"{k},{r['slopes'][0]:.3f},{r['slopes'][1]:.3f},{r['slopes'][2]:.3f},"
        f"{r['m']:.3f},{r['err']:.3f},{spread:.1f},{ms:.5f},{(ms - r['m']) * 1000:.0f}"
    )
open(f"{FIG}/table_newton.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

fig, ax = plt.subplots(figsize=(6.3, 3.9))
for (k, runs), c, mk in zip(CONFIGS.items(), COLORS, MARKERS):
    a = np.concatenate([force_acc(n)[0] for n in runs])
    f = np.concatenate([force_acc(n)[1] for n in runs])
    r = results[k]
    ax.scatter(a, f, s=9, marker=mk, color=c, alpha=0.45, linewidths=0)
    x = np.array([a.min(), a.max()])
    ax.plot(
        x,
        r["m"] * x + r["b"],
        color=c,
        lw=2,
        label=f"{k}: m = ({r['m']:.3f} ± {r['err']:.3f}) kg",
    )
ax.axhline(0, color=GREY, lw=0.6)
ax.axvline(0, color=GREY, lw=0.6)
ax.set_xlabel("a (m/s²)")
ax.set_ylabel("F (N)")
ax.legend(loc="upper left", fontsize=8)
save(fig, "newton_F_vs_a")

fig, ax = plt.subplots(figsize=(4.6, 3.2))
for i, (n, c, mk) in enumerate(zip(CONFIGS["Cart"], COLORS, MARKERS), 1):
    a, f = force_acc(n)
    m, q, sm, _ = fit_line(a, f)
    ax.scatter(a, f, s=10, marker=mk, color=c, alpha=0.45, linewidths=0)
    x = np.array([a.min(), a.max()])
    ax.plot(
        x,
        m * x + q,
        color=c,
        lw=2,
        label=f"Empty cart, trial {i}: m = ({m:.3f} ± {sm:.3f}) kg",
    )
ax.set_xlabel("a (m/s²)")
ax.set_ylabel("F (N)")
ax.legend(loc="upper left", fontsize=8)
save(fig, "newton_three_trials")

fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
for ax, (k, v), c in zip(axs, SCALE.items(), COLORS):
    bins = np.arange(min(v) - 0.015, max(v) + 0.02, 0.01)
    ax.hist(v, bins=bins, color=c, edgecolor="white", linewidth=1.5)
    ax.axvline(np.mean(v), color=DARK, lw=1, ls="--")
    ax.set_title(
        f"{k}\nmean = {np.mean(v):.3f} g, σ = {np.std(v, ddof=1):.3f} g", fontsize=8
    )
    ax.set_xticks([min(v), max(v)])
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("m (g)")
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("counts")
save(fig, "newton_scale_histograms")

run = load(3)
tx, x = column(run, "Position")
tv, v = column(run, "Velocity")
ta, a = column(run, "Acceleration (m/s²)")
fig, ax = plt.subplots(figsize=(6.3, 3.6))
ax.axhline(0, color=GREY, lw=0.8)
ax.plot(ta, a, color=ORANGE, lw=1.6, label="acceleration a (m/s²)")
ax.plot(tv, v, color=BLUE, lw=2, label="velocity v (m/s)")
ax.plot(tx, x, color=GREEN, lw=2, label="position x (m)")
for i, name, where in (
    (np.argmax(v), "v max", (4.4, 4.6)),
    (np.argmin(v), "v min", (1.85, -5.2)),
):
    a0 = np.interp(tv[i], ta, a)
    ax.axvline(tv[i], color=GREY, lw=1, ls="--")
    ax.scatter(
        [tv[i], tv[i]],
        [v[i], a0],
        s=40,
        color=[BLUE, ORANGE],
        edgecolor="white",
        zorder=5,
    )
    ax.annotate(
        f"{name}: t = {tv[i]:.2f} s\nv = {v[i]:+.2f} m/s\na = {a0:+.1f} m/s²",
        (tv[i], v[i]),
        xytext=where,
        ha="center",
        va="center",
        fontsize=7,
        bbox=dict(fc="white", ec=LIGHT),
        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8),
    )
ax.set_xlabel("t (s)")
ax.set_ylabel("x (m),  v (m/s),  a (m/s²)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
save(fig, "newton_request3_x_v_a")
