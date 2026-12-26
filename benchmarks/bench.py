"""10 exact tables for capenergy-lab.  Run: python3 -m benchmarks.bench"""
import random
import time
from fractions import Fraction as Fr

from capenergy.core import (bubble_basis, column, float_eig_extremes,
                            grid_network, hat_basis, penalty_solve,
                            quadratic_gd, ramp_lift, ritz_lift,
                            ritz_quadratic)


def pct(x):
    return f"{100 * float(x):.3f}%"


def rand_net(w, h, seed, choices=(1, 2, 4)):
    rng = random.Random(seed)
    eps = {(x, y, d): rng.choice(choices)
           for y in range(h) for x in range(w) for d in 'xy'}
    return grid_network(w, h, lambda x, y, d: eps[(x, y, d)])


def table1_readout():
    print("\n== 1. Energy readout vs charge readout (trial potential error) ==")
    print("E(u*+t d) - C = t^2 E(d) exactly; charge error is exactly linear in t")
    for kind in ('smooth', 'rough'):
        for t in (Fr(1, 10), Fr(1, 100)):
            e_errs, q_errs, q_neg = [], [], 0
            for seed in range(12):
                net = rand_net(7, 7, seed)
                plus, minus = column(7, 6, 7), column(7, 0, 7)
                C, u = net.capacitance(plus, minus)
                rng = random.Random(100 + seed)
                delta = [Fr(0)] * 49
                for y in range(7):
                    for x in range(1, 6):
                        if kind == 'smooth':
                            delta[y * 7 + x] = Fr(x * (6 - x), 9) * Fr(y - 3, 3)
                        else:
                            delta[y * 7 + x] = Fr(rng.randint(-2, 2), 2)
                v = [u[i] + t * delta[i] for i in range(49)]
                e_errs.append((net.energy(v) - C) / C)
                q = (net.charge(v, plus) - C) / C
                q_errs.append(abs(q))
                q_neg += q < 0
            print(f"{kind:6s} t={float(t):.2f}  mean |E err| {pct(sum(e_errs)/len(e_errs)):>9s}"
                  f"  mean |Q err| {pct(sum(q_errs)/len(q_errs)):>9s}"
                  f"  Q underestimates {q_neg}/12")


def table2_dual():
    print("\n== 2. Primal/dual sandwich: trial potential vs Thomson flux ==")
    for seed in range(3):
        net = rand_net(7, 7, seed)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        upper = net.energy(ramp_lift(7, 7))
        # uniform horizontal flux, 1/7 per row
        flux = [Fr(1, 7) if j == i + 1 else Fr(0) for i, j, e in net.edges]
        lower = net.flux_lower_bound(flux, plus)
        # optimal flux perturbed by a cycle flow (divergence-free)
        f2 = list(net.optimal_flux(u))
        cyc = {(8, 9): 1, (9, 16): 1, (15, 16): -1, (8, 15): -1}
        for k, (i, j, e) in enumerate(net.edges):
            if (i, j) in cyc:
                f2[k] += Fr(cyc[(i, j)], 20)
        lower2 = net.flux_lower_bound(f2, plus)
        print(f"seed {seed}: lower(uniform flux) {float(lower):.4f} < "
              f"lower(opt+cycle) {float(lower2):.4f} < C {float(C):.4f} < "
              f"upper(ramp) {float(upper):.4f}   gaps "
              f"{pct((C-lower)/C)} / {pct((upper-C)/C)}")


def table3_ritz():
    print("\n== 3. Ritz subspace (label-free energy minimisation in a basis) ==")
    net = grid_network(9, 9, lambda x, y, d:
                       4 if (x - 4) ** 2 + (y - 4) ** 2 <= 4 else 1)
    C, _ = net.capacitance(column(9, 8, 9), column(9, 0, 9))
    print(f"exact C = {float(C):.6f}; Ritz always overestimates, nested bases monotone")
    for name, basis in ([(f"poly deg {d}", bubble_basis(9, 9, d))
                         for d in range(5)] +
                        [(f"hat step {s}", hat_basis(9, 9, s)) for s in (4, 2)]):
        E, u, c = ritz_lift(net, ramp_lift(9, 9), basis)
        H, g = ritz_quadratic(net, ramp_lift(9, 9), basis)
        lmin, lmax = float_eig_extremes(H)
        print(f"{name:11s} dim {len(basis):2d}  E/C {float(E/C):.6f}  "
              f"err {pct((E-C)/C):>8s}  kappa(H) {lmax/lmin:9.1f}")


def table4_penalty():
    print("\n== 4. Soft boundary conditions (penalty loss) bias the readout low ==")
    net = grid_network(7, 7, lambda x, y, d: 4 if 2 <= x <= 3 else 1)
    plus, minus = column(7, 6, 7), column(7, 0, 7)
    C, _ = net.capacitance(plus, minus)
    fixed = {v: Fr(1) for v in plus}
    fixed.update({v: Fr(0) for v in minus})
    for lam in (1, 4, 16, 64, 256, 1024):
        u = penalty_solve(net, fixed, lam)
        viol = max(abs(u[k] - fixed[k]) for k in fixed)
        print(f"lambda {lam:5d}  E/C {float(net.energy(u)/C):.6f}  "
              f"err {pct((net.energy(u)-C)/C):>9s}  max BC violation "
              f"{float(viol):.6f}  Q+/C {float(net.charge(u, plus)/C):.6f}")


def table5_sensitivity():
    print("\n== 5. Layout gradient dC/deps_e = (du_e)^2: concentration + concavity ==")
    shares = {q: [] for q in (Fr(1, 20), Fr(1, 10), Fr(1, 4))}
    for seed in range(8):
        net = rand_net(9, 9, seed, choices=(1, 2, 4, 8))
        C, u = net.capacitance(column(9, 8, 9), column(9, 0, 9))
        s = sorted(net.sensitivities(u), reverse=True)
        for q in shares:
            k = max(1, int(len(s) * q))
            shares[q].append(sum(s[:k]) / sum(s))
    for q, vals in shares.items():
        print(f"top {pct(q)} of edges hold mean {pct(sum(vals)/len(vals))} "
              f"of total sensitivity (8 layouts)")
    # dielectric patch eps 1 -> 4: linear (gradient) prediction vs exact gain
    net = rand_net(9, 9, 3, choices=(1, 2, 4, 8))
    plus, minus = column(9, 8, 9), column(9, 0, 9)
    C, u = net.capacitance(plus, minus)
    sens = net.sensitivities(u)
    for (px, py) in [(1, 4), (4, 4), (7, 4), (4, 0)]:
        patch = [k for k, (i, j, e) in enumerate(net.edges)
                 if abs(i % 9 - px) <= 1 and abs(i // 9 - py) <= 1
                 and abs(j % 9 - px) <= 1 and abs(j // 9 - py) <= 1]
        pred = sum(3 * net.edges[k][2] * sens[k] for k in patch)
        eps2 = [4 * e if k in patch else e
                for k, (_, _, e) in enumerate(net.edges)]
        C2, _ = net.with_eps(eps2).capacitance(plus, minus)
        print(f"patch at ({px},{py}): gradient predicts +{pct(pred/C)}, "
              f"exact +{pct((C2-C)/C)} (concave: exact < linear)")


def table6_matrix():
    print("\n== 6. Maxwell capacitance matrix and shielding ==")
    net = grid_network(9, 7, lambda x, y, d: 4 if (x == 4 and y >= 3) else 1)
    for seg in [(3, 3), (2, 4), (1, 5), (0, 6)]:
        terms = [column(9, 0, 7), {y * 9 + 4 for y in range(seg[0], seg[1] + 1)},
                 column(9, 8, 7)]
        M = net.capacitance_matrix(terms)
        t = -M[1][2] / M[1][1]
        c_float = M[2][1] * t + M[2][2]
        c_grounded, _ = net.capacitance(terms[2], terms[0] | terms[1])
        c_absent, _ = net.capacitance(terms[2], terms[0])
        print(f"shield rows {seg}: mutual -M02 {float(-M[0][2]):.4f}  "
              f"C absent {float(c_absent):.4f}  floating {float(c_float):.4f} "
              f"(V={float(t):.3f})  grounded readout {float(c_grounded):.4f}  "
              f"row sums {[float(sum(r)) for r in M]}")


def table7_fringing():
    print("\n== 7. Fringing field and mesh refinement (exact solves) ==")
    for margin in (0, 2, 4, 6):
        w, h = 9, 9 + 2 * margin
        plus = {(margin + y) * w + 6 for y in range(9)}
        minus = {(margin + y) * w + 2 for y in range(9)}
        C, _ = grid_network(w, h).capacitance(plus, minus)
        print(f"domain margin {margin}: C {float(C):.6f} "
              f"(ideal plate formula 2.25, ratio {float(C)/2.25:.4f})")
    prev = None
    for k in (1, 2, 3, 4):
        w, h = 6 * k + 1, 12 * k + 1
        plus = {y * w + 4 * k for y in range(3 * k, 9 * k + 1)}
        minus = {y * w + 2 * k for y in range(3 * k, 9 * k + 1)}
        C, _ = grid_network(w, h).capacitance(plus, minus)
        diff = "" if prev is None else f"  change {float(C-prev):+.6f}"
        print(f"refinement k={k} ({w}x{h} nodes): C {float(C):.6f}{diff}")
        prev = C


def table8_contrast():
    print("\n== 8. Material contrast saturation and Wiener bounds ==")
    for ei in (Fr(1, 16), Fr(1, 4), Fr(1), Fr(4), Fr(16), Fr(64), Fr(256)):
        net = grid_network(9, 9, lambda x, y, d, ei=ei:
                           ei if 3 <= x <= 5 and 3 <= y <= 5 else 1)
        C, _ = net.capacitance(column(9, 8, 9), column(9, 0, 9))
        print(f"inclusion eps {float(ei):8.3f}: C {float(C):.6f}")
    tight = []
    for seed in range(10):
        rng = random.Random(50 + seed)
        vals = {(x, y): rng.choice([1, 4]) for y in range(6) for x in range(6)}
        net = grid_network(6, 6, lambda x, y, d: vals[(x, y)])
        C, _ = net.capacitance(column(6, 5, 6), column(6, 0, 6))
        f4 = Fr(sum(1 for v in vals.values() if v == 4), 36)
        arith = (1 - f4) + 4 * f4
        harm = 1 / ((1 - f4) + f4 / 4)
        assert harm * Fr(6, 5) <= C <= arith * Fr(6, 5)
        tight.append((C / Fr(6, 5) - harm) / (arith - harm))
    print(f"Wiener bounds hold 10/10; C sits at mean {pct(sum(tight)/len(tight))} "
          f"of the harmonic->arithmetic interval")


def table9_ratio():
    print("\n== 9. Capacitor ratio matching by layout gradient ==")
    # common plate left, two unit caps right (top/bottom), knobs = eps
    # multiplier of top-half / bottom-half dielectric
    def build(mtop, mbot):
        return grid_network(9, 9, lambda x, y, d:
                            (mtop if y >= 5 else mbot) if 3 <= x <= 5 else 1)
    terms = [column(9, 0, 9), {y * 9 + 8 for y in range(5, 9)},
             {y * 9 + 8 for y in range(0, 4)}]
    net = build(Fr(21, 20), Fr(1))          # top dielectric 5% high
    M = net.capacitance_matrix(terms)
    ca, cb = -M[1][0], -M[2][0]
    print(f"initial mutual caps {float(ca):.6f} / {float(cb):.6f}, "
          f"ratio deviation {pct(ca/cb - 1)}")
    # sensitivities of ca, cb to the two knobs via dM_ab/deps_e formula
    sols = []
    for b in range(3):
        fixed = {}
        for a in range(3):
            for v in terms[a]:
                fixed[v] = Fr(1 if a == b else 0)
        sols.append(net.solve_dirichlet(fixed))
    sens = [[Fr(0), Fr(0)], [Fr(0), Fr(0)]]   # [cap][knob]
    for k, (i, j, e) in enumerate(net.edges):
        x, y = i % 9, i // 9
        if not (3 <= x <= 5):
            continue
        knob = 0 if y >= 5 else 1
        for cap, a in enumerate((1, 2)):
            dM = (sols[a][i] - sols[a][j]) * (sols[0][i] - sols[0][j])
            sens[cap][knob] += -dM * e        # knob multiplies eps
    # solve linearised: ca + s_a . d = cb + s_b . d, and keep ca+cb fixed
    from capenergy.core import solve_linear
    A = [[sens[0][0] - sens[1][0], sens[0][1] - sens[1][1]],
         [sens[0][0] + sens[1][0], sens[0][1] + sens[1][1]]]
    d = solve_linear(A, [cb - ca, Fr(0)])
    print(f"knob adjustments (linearised): top {pct(d[0])}, bottom {pct(d[1])}")
    net2 = build(Fr(21, 20) * (1 + d[0]), 1 * (1 + d[1]))
    M2 = net2.capacitance_matrix(terms)
    ca2, cb2 = -M2[1][0], -M2[2][0]
    print(f"after exact re-solve: {float(ca2):.6f} / {float(cb2):.6f}, "
          f"ratio deviation {pct(ca2/cb2 - 1)}, "
          f"total change {pct((ca2+cb2)/(ca+cb) - 1)}")


def table10_training():
    print("\n== 10. Label-free training dynamics and amortisation ==")
    net = grid_network(9, 9, lambda x, y, d:
                       4 if (x - 4) ** 2 + (y - 4) ** 2 <= 4 else 1)
    C, _ = net.capacitance(column(9, 8, 9), column(9, 0, 9))
    for name, basis in [("poly deg 2", bubble_basis(9, 9, 2)),
                        ("poly deg 3", bubble_basis(9, 9, 3)),
                        ("hat step 2", hat_basis(9, 9, 2))]:
        H, g = ritz_quadratic(net, ramp_lift(9, 9), basis)
        lmin, lmax = float_eig_extremes(H)
        ex = quadratic_gd(H, g, [Fr(0)] * len(g), Fr(1, int(lmax) + 2), 60)
        steps = next((i for i, v in enumerate(ex) if v <= C * Fr(9, 1000)),
                     None)
        print(f"{name:11s} dim {len(basis):2d} kappa {lmax/lmin:8.1f}  "
              f"GD steps to energy excess <=0.9% of C: {steps}  "
              f"excess after 60: {pct(ex[-1]/C)}")
    # amortised operator: average optimal coefficients over training
    # layouts (inclusion position varies), applied unchanged to test layouts
    basis = hat_basis(9, 9, 2)
    lift = ramp_lift(9, 9)

    def layout(cx, cy, ei):
        return grid_network(9, 9, lambda x, y, d:
                            ei if (x - cx) ** 2 + (y - cy) ** 2 <= 4 else 1)
    train = [(3, 4), (4, 3), (5, 4), (4, 5)]
    coeffs = []
    for cx, cy in train:
        _, _, c = ritz_lift(layout(cx, cy, 4), lift, basis)
        coeffs.append(c)
    c_avg = [sum(c[i] for c in coeffs) / len(coeffs)
             for i in range(len(basis))]
    for label, (cx, cy, ei) in [("held-out position", (4, 4, 4)),
                                ("contrast shift eps=16", (4, 4, 16)),
                                ("contrast shift eps=64", (4, 4, 64))]:
        net_t = layout(cx, cy, ei)
        Ct, _ = net_t.capacitance(column(9, 8, 9), column(9, 0, 9))
        u_am = [lift[v] + sum(c_avg[a] * basis[a][v]
                              for a in range(len(basis))) for v in range(81)]
        E_ritz, _, _ = ritz_lift(net_t, lift, basis)
        print(f"{label:24s} amortised err {pct((net_t.energy(u_am)-Ct)/Ct):>8s}"
              f"  per-layout Ritz err {pct((E_ritz-Ct)/Ct):>8s}"
              f"  ramp err {pct((net_t.energy(lift)-Ct)/Ct):>8s}")


if __name__ == '__main__':
    t0 = time.time()
    for fn in (table1_readout, table2_dual, table3_ritz, table4_penalty,
               table5_sensitivity, table6_matrix, table7_fringing,
               table8_contrast, table9_ratio, table10_training):
        fn()
    print(f"\nall 10 tables exact, {time.time()-t0:.1f}s")
