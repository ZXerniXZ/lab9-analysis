"""Part 3.2 - Inclined rail. Fits F = m a + b with the encoder acceleration,
gets the angle from the intercept (b = -m g sin θ), from b vs mass over all
configurations, and from the free motion of the cart (up and down slopes)."""

from common import *

HORIZONTAL = [3, 4, 5]
INCLINED = {
    "Cart": ([18, 19, 20], 0.23601),
    "Cart + 250 g": ([21, 22, 23], 0.48918),
    "Cart + 500 g": ([24, 25, 26], 0.74290),
    "Cart + 750 g": ([28, 29], 0.99659),
}
FREE = [15, 16, 17]


def force_acc(n):
    run = load(n)
    tf, f = column(run, "Force (N)")
    ta, a = column(run, "Acceleration (m/s²)")
    return a, np.interp(ta, tf, f)


def combine(runs):
    fits = [fit_line(*force_acc(n)) for n in runs]
    m, sm = mean_err([f[0] for f in fits])
    b, sb = mean_err([f[1] for f in fits])
    return (
        m,
        max(sm, np.mean([f[2] for f in fits])),
        b,
        max(sb, np.mean([f[3] for f in fits])),
    )


def angle(m, sm, b, sb):
    s = -b / (m * G)
    return np.degrees(np.arcsin(s)), np.degrees(
        s * np.hypot(sb / b, sm / m) / np.sqrt(1 - s**2)
    )


fig, ax = plt.subplots(figsize=(6.3, 3.9))
inset = ax.inset_axes([0.60, 0.07, 0.38, 0.42])
lines = {}
for name, runs, c, mk in (
    ("Horizontal rail", HORIZONTAL, BLUE, "o"),
    ("Inclined rail", INCLINED["Cart"][0], ORANGE, "s"),
):
    m, sm, b, sb = combine(runs)
    lines[name] = b
    a = np.concatenate([force_acc(n)[0] for n in runs])
    f = np.concatenate([force_acc(n)[1] for n in runs])
    x = np.array([a.min(), a.max()])
    ax.scatter(a, f, s=9, marker=mk, color=c, alpha=0.4, linewidths=0)
    ax.plot(
        x,
        m * x + b,
        color=c,
        lw=2,
        label=f"{name}: m = ({m:.3f} ± {sm:.3f}) kg, b = ({b:+.3f} ± {sb:.3f}) N",
    )
    near = np.abs(a) < 1
    inset.scatter(a[near], f[near], s=6, marker=mk, color=c, alpha=0.35, linewidths=0)
    inset.plot([-1, 1], [b - m, b + m], color=c, lw=2)
b_inc = lines["Inclined rail"]
inset.annotate(
    "",
    xy=(0, b_inc),
    xytext=(0, 0),
    arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.2, shrinkA=0, shrinkB=0),
)
inset.text(
    0.08,
    b_inc / 2,
    f"$mg\\sin\\theta$\n= {-b_inc:.2f} N",
    va="center",
    fontsize=7,
    bbox=dict(fc="white", ec="none", pad=1),
)
inset.set_xlim(-1, 1)
inset.set_ylim(-0.45, 0.3)
inset.tick_params(labelsize=7)
inset.set_title("zoom around a = 0", fontsize=7, color=GREY)
for side in ("top", "right"):
    inset.spines[side].set_visible(True)
ax.axhline(0, color=GREY, lw=0.6)
ax.axvline(0, color=GREY, lw=0.6)
ax.set_xlabel("a (m/s²)  [encoder]")
ax.set_ylabel("F (N)")
ax.legend(loc="upper left", fontsize=7.5)
save(fig, "incline_F_vs_a")

rows = ["configuration,m_fit,sigma,m_scale,b,sigma,theta,sigma"]
masses, intercepts, errs = [], [], []
fig, ax = plt.subplots(figsize=(6.3, 3.9))
for (name, (runs, ms)), c, mk in zip(INCLINED.items(), COLORS, MARKERS):
    m, sm, b, sb = combine(runs)
    th, sth = angle(m, sm, b, sb)
    rows.append(f"{name},{m:.3f},{sm:.3f},{ms:.3f},{b:.3f},{sb:.3f},{th:.2f},{sth:.2f}")
    masses.append(ms)
    intercepts.append(b)
    errs.append(sb)
    a = np.concatenate([force_acc(n)[0] for n in runs])
    f = np.concatenate([force_acc(n)[1] for n in runs])
    x = np.array([a.min(), a.max()])
    ax.scatter(a, f, s=7, marker=mk, color=c, alpha=0.35, linewidths=0)
    ax.plot(
        x,
        m * x + b,
        color=c,
        lw=2,
        label=f"{name}: m = ({m:.3f} ± {sm:.3f}) kg, b = ({b:.3f} ± {sb:.3f}) N",
    )
ax.axhline(0, color=GREY, lw=0.6)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_xlabel("a (m/s²)  [encoder]")
ax.set_ylabel("F (N)")
ax.legend(loc="upper left", fontsize=7.5)
save(fig, "incline_F_vs_a_all")

masses, intercepts, errs = map(np.array, (masses, intercepts, errs))
w = 1 / errs**2
k = np.sum(w * masses * intercepts) / np.sum(w * masses**2)
sk = 1 / np.sqrt(np.sum(w * masses**2))
th_all = np.degrees(np.arcsin(-k / G))
sth_all = np.degrees(sk / G / np.cos(np.radians(th_all)))

fig, ax = plt.subplots(figsize=(3.6, 2.9))
ax.errorbar(
    masses,
    intercepts,
    yerr=errs,
    fmt="o",
    ms=5,
    color=ORANGE,
    capsize=3,
    label="data (mean of trials)",
)
ax.plot(
    [0, 1.05],
    [0, 1.05 * k],
    color=DARK,
    lw=1.2,
    label=f"fit b = −g sinθ·m\nθ = ({th_all:.2f} ± {sth_all:.2f})°",
)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xlabel("m_scale (kg)")
ax.set_ylabel("intercept b (N)")
ax.legend(fontsize=7, loc="lower left")
save(fig, "incline_b_vs_m")


def free_segments(n, min_length=0.15):
    run = load(n)
    tv, v = column(run, "Velocity")
    ta, a = column(run, "Acceleration (m/s²)")
    good = (np.abs(np.interp(tv, ta, a)) < 2) & (np.abs(v) > 0.08)
    segments, current = [], []
    for i in range(len(tv)):
        if good[i] and (not current or np.sign(v[i]) == np.sign(v[current[-1]])):
            current.append(i)
        else:
            if len(current) > 1 and tv[current[-1]] - tv[current[0]] > min_length:
                segments.append(current)
            current = [i] if good[i] else []
    if len(current) > 1 and tv[current[-1]] - tv[current[0]] > min_length:
        segments.append(current)
    out = []
    for s in segments:
        cut = max(1, len(s) // 10)
        s = np.array(s)[cut:-cut]
        slope, q, err, _ = fit_line(tv[s], v[s])
        out.append(("down" if v[s].mean() > 0 else "up", slope, err, tv[s], q))
    return tv, v, out


down, up = [], []
for n in FREE:
    for kind, slope, *_ in free_segments(n)[2]:
        (down if kind == "down" else up).append(slope)
a_down, s_down = mean_err(down)
a_up, s_up = mean_err(up)
sin_th = (a_up + a_down) / (2 * G)
th_free = np.degrees(np.arcsin(sin_th))
sth_free = np.degrees(np.hypot(s_up, s_down) / (2 * G) / np.cos(np.radians(th_free)))
mu = (a_up - a_down) / (2 * G * np.cos(np.radians(th_free)))
print(
    f"free motion: a_down = {a_down:.3f} ± {s_down:.3f}, a_up = {a_up:.3f} ± {s_up:.3f} m/s²"
)
print(f"theta = {th_free:.2f} ± {sth_free:.2f} deg, mu = {mu:.4f}")

tv, v, segs = free_segments(15)
fig, ax = plt.subplots(figsize=(6.3, 3.2))
ax.plot(tv, v, color="#9c9c9c", lw=1.5, label="velocity (encoder)")
shown = set()
for kind, slope, err, ts, q in segs:
    label = None
    if kind not in shown:
        label = f"going {kind}: slope = ({slope:.3f} ± {err:.3f}) m/s²"
        shown.add(kind)
    ax.plot(
        ts,
        slope * ts + q,
        color=ORANGE if kind == "down" else BLUE,
        lw=2.5,
        label=label,
    )
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xlabel("t (s)")
ax.set_ylabel("v (m/s)")
ax.legend(loc="lower left", fontsize=7.5)
save(fig, "incline_free_motion")

rows += [
    "",
    "method,theta,sigma",
    "goniometer,4.0,0.5",
    "h/l (h = 9.3 cm; l = 127 cm),4.20,0.05",
    f"static force F = 0.158 N,{np.degrees(np.arcsin(0.158 / (0.23601 * G))):.2f},",
    f"free motion,{th_free:.2f},{sth_free:.2f}",
    f"intercept vs mass,{th_all:.2f},{sth_all:.2f}",
]
open(f"{FIG}/table_incline.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
