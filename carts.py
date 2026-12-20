"""Part 3.4 - Collisions between the two carts. Velocities before and after the
collision (red axis flipped, blue moving in +x), momentum and kinetic energy
ratios, predictions from the elastic formulas or from p conservation for the
Velcro collisions, and one v(t) plot per configuration."""

from common import *
from matplotlib.lines import Line2D

M_RED, S_RED, M_BLUE, M_EXTRA = 0.278, 0.005, 0.2752, 0.50688
CONFIGS = [
    ("elastic", "equal masses", [36, 37, 38], M_RED, M_BLUE),
    ("elastic", "red + 500 g", [39, 40, 41], M_RED + M_EXTRA, M_BLUE),
    ("elastic", "blue + 500 g", [42, 43, 44], M_RED, M_BLUE + M_EXTRA),
    ("inelastic", "equal masses", [45, 46, 47], M_RED, M_BLUE),
    ("inelastic", "red + 500 g", [48, 49, 50], M_RED + M_EXTRA, M_BLUE),
    ("inelastic", "blue + 500 g", [51, 52, 53], M_RED, M_BLUE + M_EXTRA),
]
SHOWN = [37, 39, 42, 45, 48, 51]


def analyse(n, kind, mr, mb):
    run = load(n)
    tr, vr = column(run, "Velocity, Red")
    tb, vb = column(run, "Velocity, Blue")
    vr = -vr
    tc = tr[np.where(np.abs(vr) > 0.05)[0][0]]
    sign = np.sign(np.median(vb[(tb > tc - 0.35) & (tb < tc - 0.05)]))
    vr, vb = sign * vr, sign * vb

    def avg(t, v, lo, hi):
        return v[(t > tc + lo) & (t < tc + hi)].mean()

    vri, vbi = avg(tr, vr, -0.2, -0.03), avg(tb, vb, -0.2, -0.03)
    vrf, vbf = avg(tr, vr, 0.15, 0.45), avg(tb, vb, 0.15, 0.45)
    if kind == "elastic":
        pred_r = ((mr - mb) * vri + 2 * mb * vbi) / (mr + mb)
        pred_b = (2 * mr * vri + (mb - mr) * vbi) / (mr + mb)
        k_expected = 1.0
    else:
        pred_r = pred_b = (mr * vri + mb * vbi) / (mr + mb)
        k_expected = mb / (mr + mb)
    p_ratio = (mr * vrf + mb * vbf) / (mr * vri + mb * vbi)
    k_ratio = (mr * vrf**2 + mb * vbf**2) / (mr * vri**2 + mb * vbi**2)
    return dict(
        tc=tc,
        tr=tr,
        vr=vr,
        tb=tb,
        vb=vb,
        vri=vri,
        vbi=vbi,
        vrf=vrf,
        vbf=vbf,
        pred_r=pred_r,
        pred_b=pred_b,
        p_ratio=p_ratio,
        k_ratio=k_ratio,
        k_expected=k_expected,
    )


R, LABEL = {}, {}
rows = [
    "run,collision,configuration,m_red,m_blue,v_red_i,v_blue_i,v_red_f,v_blue_f,"
    "v_red_f predicted,v_blue_f predicted,p_f/p_i,K_f/K_i,K_f/K_i expected"
]
for i, (kind, name, runs, mr, mb) in enumerate(CONFIGS, 1):
    for n in runs:
        r = analyse(n, kind, mr, mb)
        R[n] = r
        LABEL[n] = (i, kind, name, runs)
        rows.append(
            f"{n},{kind},{name},{mr:.4f},{mb:.4f},{r['vri']:+.3f},{r['vbi']:+.3f},{r['vrf']:+.3f},{r['vbf']:+.3f},"
            f"{r['pred_r']:+.3f},{r['pred_b']:+.3f},{r['p_ratio']:.3f},{r['k_ratio']:.3f},{r['k_expected']:.3f}"
        )
open(f"{FIG}/table_carts.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

LEGEND = [
    Line2D([], [], color=BLUE, lw=2, label="blue cart (pushed)"),
    Line2D([], [], color=RED, lw=2, label="red cart (initially at rest)"),
    Line2D(
        [], [], color=GREY, lw=1.2, ls=":", label="predicted velocity after collision"
    ),
]


def draw(ax, n):
    r = R[n]
    i, kind, name, runs = LABEL[n]
    for t, v, c, pred in (
        (r["tb"], r["vb"], BLUE, r["pred_b"]),
        (r["tr"], r["vr"], RED, r["pred_r"]),
    ):
        part = (t > r["tc"] - 0.6) & (t < r["tc"] + 0.7)
        ax.plot(t[part] - r["tc"], v[part], color=c, lw=2)
        ax.plot([0.15, 0.7], [pred, pred], color=c, lw=1.2, ls=":")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    title = "Elastic" if kind == "elastic" else "Inelastic (Velcro)"
    ax.set_title(
        f"{i} · {title}, {name} (runs {runs[0]}–{runs[-1]})\nshown: run {n}",
        fontsize=8.5,
        loc="left",
    )
    ax.set_xlabel("t − t_collision (s)")
    ax.set_ylabel("v (m/s)")


for n in SHOWN:
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    draw(ax, n)
    fig.legend(
        handles=LEGEND,
        fontsize=7.5,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.0),
    )
    save(fig, f"carts_cluster{LABEL[n][0]}_run{n}")

fig, axs = plt.subplots(3, 2, figsize=(8.3, 10.0))
for ax, n in zip(axs.T.flatten(), SHOWN):
    draw(ax, n)
fig.legend(
    handles=LEGEND, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0)
)
fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.0)
save(fig, "carts_all_clusters")
