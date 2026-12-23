"""Part 4 - Friction. Static: peak pushing force on the books (runs 55, 56),
mu_s = F_max / (m g). Dynamic: run 58, linear fits of v(t) going down and
going up the inclined rail, then sin θ = (a_up + a_down) / 2g and
mu_d = (a_up - a_down) / (2 g cos θ)."""

from common import *

BOOK_1, BOOK_2 = 0.24883, 0.30268

run = load(58)
tv, v = column(run, "Velocity")
ta, a = column(run, "Acceleration (m/s²)")
good = (np.abs(np.interp(tv, ta, a)) < 2) & (np.abs(v) > 0.05)
segments, current = [], []
for i in range(len(tv)):
    if good[i] and (
        not current
        or (np.sign(v[i]) == np.sign(v[current[-1]]) and tv[i] - tv[current[-1]] < 0.08)
    ):
        current.append(i)
    else:
        if len(current) > 1 and tv[current[-1]] - tv[current[0]] > 0.5:
            segments.append(current)
        current = [i] if good[i] else []

fits = []
for s in segments:
    cut = max(1, len(s) // 10)
    s = np.array(s)[cut:-cut]
    slope, q, err, _ = fit_line(tv[s], v[s])
    fits.append(("down" if v[s].mean() > 0 else "up", slope, tv[s], q))

a_down, s_down = mean_err([f[1] for f in fits if f[0] == "down"])
a_up, s_up = mean_err([f[1] for f in fits if f[0] == "up"])
theta = np.degrees(np.arcsin((a_up + a_down) / (2 * G)))
s_theta = np.degrees(np.hypot(s_up, s_down) / (2 * G) / np.cos(np.radians(theta)))
mu = (a_up - a_down) / (2 * G * np.cos(np.radians(theta)))
s_mu = np.hypot(s_up, s_down) / (2 * G)
print(
    f"a_down = {a_down:.3f} ± {s_down:.3f}, a_up = {a_up:.3f} ± {s_up:.3f} m/s² ({len(fits)} intervals)"
)
print(f"theta = {theta:.2f} ± {s_theta:.2f} deg, mu_d = {mu:.4f} ± {s_mu:.4f}")

fig, ax = plt.subplots(figsize=(6.3, 3.0))
first = tv < tv[0] + 20
ax.plot(tv[first], v[first], color="#9c9c9c", lw=1.3)
shown = set()
for kind, slope, ts, q in fits:
    if ts[0] > tv[0] + 20:
        continue
    label = None
    if kind not in shown:
        value = (a_down, s_down) if kind == "down" else (a_up, s_up)
        label = f"going {kind}: a = ({value[0]:.3f} ± {value[1]:.3f}) m/s²"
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
ax.set_title(
    f"θ = ({theta:.2f} ± {s_theta:.2f})°,   μ_d = {mu:.4f} ± {s_mu:.4f}   (mean of all {len(fits)} intervals)",
    fontsize=8,
)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
save(fig, "friction_dynamic")

fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8), sharey=True)
for ax, n, mass, name in (
    (axs[0], 55, BOOK_1, "book 1"),
    (axs[1], 56, BOOK_1 + BOOK_2, "books 1 + 2"),
):
    t, f = column(load(n), "Force (N)")
    push = -f
    i = np.argmax(push)
    sliding = np.median(push[(t > t[i] + 0.1) & (push > 0.2 * push[i])])
    print(
        f"run {n} ({name}): F_max = {push[i]:.2f} N, mu_s = {push[i] / (mass * G):.2f}, mu_k = {sliding / (mass * G):.2f}"
    )
    ax.plot(t, push, color=BLUE, lw=1.6)
    ax.scatter([t[i]], [push[i]], s=40, color=ORANGE, edgecolor="white", zorder=4)
    ax.annotate(
        f"F_max = {push[i]:.2f} N",
        (t[i], push[i]),
        xytext=(-6, 8),
        textcoords="offset points",
        ha="right",
        fontsize=7,
    )
    ax.set_title(
        f"{name} (m = {mass * 1000:.1f} g):  μ_s = {push[i] / (mass * G):.2f}",
        fontsize=8,
    )
    ax.set_xlabel("t (s)")
    ax.axhline(0, color=GREY, lw=0.6)
axs[0].set_ylabel("pushing force (N)")
save(fig, "friction_static")
