"""Part 3.3 - Collisions against the wall. The collision interval is where the
encoder velocity changes; the impulse is the integral of the force there and
is compared with m (v_f - v_i). Also e = |v_f / v_i| and K_f / K_i = e^2.
The cart mass with the magnetic bumper (0.278 kg) is estimated from momentum
conservation in the cart-cart collisions."""

from common import *

M_CART, S_M = 0.278, 0.005
M_EXTRA = 0.50688
MASS = {
    30: M_CART,
    31: M_CART,
    32: M_CART,
    33: M_CART + M_EXTRA,
    34: M_CART + M_EXTRA,
    35: M_CART + M_EXTRA,
}
NAME = {
    30: "cart, trial 1",
    31: "cart, trial 2",
    32: "cart, trial 3",
    33: "cart + 500 g, trial 1",
    34: "cart + 500 g, trial 2",
    35: "cart + 500 g, trial 3",
}


def analyse(n):
    run = load(n)
    red = ", Red" if n == 35 else ""
    tf, f = column(run, "Force" + red)
    tv, v = column(run, "Velocity" + red)
    tx, x = column(run, "Position" + red)
    ta, a = column(run, "Acceleration" + red + " (")
    i = np.where((v[:-1] > 0) & (v[1:] <= 0))[0][0]
    tc = tv[i]
    f = f - np.median(f[(tf > tc - 0.8) & (tf < tc - 0.3)])
    v_before = np.median(v[(tv > tc - 0.8) & (tv < tc - 0.5)])
    v_after = np.median(v[(tv > tc + 0.5) & (tv < tc + 0.8)])
    dv = v_before - v_after
    t0 = tv[np.where((tv < tc) & (v > v_before - 0.03 * dv))[0][-1]]
    t1 = tv[np.where((tv > tc) & (v < v_after + 0.03 * dv))[0][0]]
    dt = np.median(np.diff(tf))
    inside = (tf >= t0 - dt) & (tf <= t1 + dt)
    impulse = np.trapezoid(f[inside], tf[inside])
    s_impulse = 0.5 * dt * np.abs(f[inside]).max()
    before = (tv > t0 - 0.25) & (tv < t0 - 0.02)
    after = (tv > t1 + 0.02) & (tv < t1 + 0.25)
    vi, vf = v[before].mean(), v[after].mean()
    svi, svf = max(v[before].std(ddof=1), 0.001), max(v[after].std(ddof=1), 0.001)
    m = MASS[n]
    dp = m * (vf - vi)
    sdp = np.hypot(m * np.hypot(svi, svf), S_M * (vf - vi))
    e = -vf / vi
    se = e * np.hypot(svi / vi, svf / vf)
    return dict(
        n=n,
        m=m,
        tc=tc,
        t0=t0,
        t1=t1,
        vi=vi,
        vf=vf,
        dp=dp,
        sdp=sdp,
        I=impulse,
        sI=s_impulse,
        e=e,
        se=se,
        points=int(inside.sum()),
        tf=tf,
        f=f,
        tv=tv,
        v=v,
        tx=tx,
        x=x,
        ta=ta,
        a=a,
        fi0=tf[inside][0],
        fi1=tf[inside][-1],
    )


R = {n: analyse(n) for n in MASS}
rows = [
    "run,configuration,m,v_i,v_f,dp,sigma,I,sigma,I/dp,force samples,e,sigma,Kf/Ki,sigma"
]
for r in R.values():
    rows.append(
        f"{r['n']},{NAME[r['n']]},{r['m']:.4f},{r['vi']:+.3f},{r['vf']:+.3f},{r['dp']:.4f},{r['sdp']:.4f},"
        f"{r['I']:.4f},{r['sI']:.4f},{r['I'] / r['dp']:.2f},{r['points']},{r['e']:.3f},{r['se']:.3f},"
        f"{r['e']**2:.2f},{2 * r['e'] * r['se']:.2f}"
    )
open(f"{FIG}/table_wall.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

r = R[31]
fig, axs = plt.subplots(4, 1, figsize=(6.3, 6.0), sharex=True)
panels = [
    (r["tx"], r["x"], GREEN, "x (m)"),
    (r["tv"], r["v"], BLUE, "v (m/s)"),
    (r["ta"], r["a"], ORANGE, "a (m/s²)"),
    (r["tf"], r["f"], YELLOW, "F (N)"),
]
for ax, (t, y, c, label) in zip(axs, panels):
    ax.plot(t, y, color=c, lw=1.8)
    if label == "F (N)":
        ax.scatter(t, y, s=10, color=c)
    ax.set_ylabel(label)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvspan(r["t0"] - 0.25, r["t0"] - 0.02, color="#9c9c9c", alpha=0.18, lw=0)
    ax.axvspan(r["t1"] + 0.02, r["t1"] + 0.25, color="#9c9c9c", alpha=0.18, lw=0)
    ax.axvspan(r["t0"], r["t1"], color=YELLOW, alpha=0.15, lw=0)
axs[1].text(
    r["t0"] - 0.135,
    r["vi"] - 0.12,
    f"v_i = {r['vi']:+.3f}",
    ha="center",
    va="top",
    fontsize=7,
)
axs[1].text(
    r["t1"] + 0.135,
    r["vf"] + 0.12,
    f"v_f = {r['vf']:+.3f}",
    ha="center",
    va="bottom",
    fontsize=7,
)
for xpos, word in (
    (r["t0"] - 0.135, "before"),
    ((r["t0"] + r["t1"]) / 2, "collision"),
    (r["t1"] + 0.135, "after"),
):
    axs[0].text(
        xpos,
        1.02,
        word,
        transform=axs[0].get_xaxis_transform(),
        ha="center",
        fontsize=7,
        color=GREY,
    )
axs[-1].set_xlabel("t (s)")
axs[0].set_xlim(r["tc"] - 0.9, r["tc"] + 0.9)
save(fig, "wall_x_v_a_F")

fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7))
for ax, n, kind in ((axs[0], 34, "slow collision"), (axs[1], 32, "fast collision")):
    r = R[n]
    t = r["tf"] - r["tc"]
    show = (t > -0.45) & (t < 0.45)
    area = show & (r["tf"] >= r["fi0"]) & (r["tf"] <= r["fi1"])
    ax.fill_between(t[area], r["f"][area], 0, color=YELLOW, alpha=0.3, lw=0)
    ax.plot(t[show], r["f"][show], color=YELLOW, lw=1.5)
    ax.scatter(t[show], r["f"][show], s=14, color=DARK, zorder=4)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_title(
        f"{NAME[n]} ({kind})\nI = ({r['I']:.3f} ± {r['sI']:.3f}) N·s,  Δp = ({r['dp']:.3f} ± {r['sdp']:.3f}) N·s",
        fontsize=7.5,
    )
    ax.set_xlabel("t − t_c (s)")
axs[0].set_ylabel("F (N)")
save(fig, "wall_force_pulses")

r = R[31]
t, v2 = r["tv"], r["v"] ** 2
show = (t > r["tc"] - 1.0) & (t < r["tc"] + 1.0)
fig, ax = plt.subplots(figsize=(6.3, 3.0))
ax.plot(t[show], v2[show], color=BLUE, lw=2)
ax.axvspan(r["t0"], r["t1"], color=YELLOW, alpha=0.15, lw=0)
for lo, hi, vv in (
    (r["t0"] - 0.8, r["t0"] - 0.02, r["vi"]),
    (r["t1"] + 0.02, r["t1"] + 0.8, r["vf"]),
):
    part = (t > lo) & (t < hi)
    k, q, sk, _ = fit_line(t[part], v2[part])
    ax.plot(t[part], k * t[part] + q, color=DARK, lw=1, ls="--")
    print(
        f"v^2 slope {k:.4f} ± {sk:.4f} m²/s³ -> mu ≈ {abs(k) / (2 * G * abs(vv)):.4f}"
    )
ax.text(
    r["t0"] - 0.4,
    r["vi"] ** 2 + 0.03,
    f"v_i² = {r['vi']**2:.3f} m²/s²",
    ha="center",
    fontsize=7,
)
ax.text(
    r["t1"] + 0.4,
    r["vf"] ** 2 - 0.04,
    f"v_f² = {r['vf']**2:.3f} m²/s²",
    ha="center",
    fontsize=7,
)
ax.set_title(
    f"cart, trial 2:  K_f/K_i = v_f²/v_i² = {(r['vf'] / r['vi'])**2:.2f}", fontsize=8
)
ax.set_xlabel("t (s)")
ax.set_ylabel("v² (m²/s²)")
save(fig, "wall_v_squared")
