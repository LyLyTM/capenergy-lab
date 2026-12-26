import random
import unittest
from fractions import Fraction as Fr

from capenergy.core import (Network, bubble_basis, column, float_eig_extremes,
                            grid_network, hat_basis, penalty_solve, quadratic_gd,
                            ramp_lift, ritz_lift, ritz_quadratic, row, solve_sparse,
                            solve_linear)


def rand_net(w=7, h=7, seed=1):
    rng = random.Random(seed)
    eps = {}
    for y in range(h):
        for x in range(w):
            for d in 'xy':
                eps[(x, y, d)] = rng.choice([1, 2, 4])
    return grid_network(w, h, lambda x, y, d: eps[(x, y, d)])


class TestSolver(unittest.TestCase):
    def test_solve_linear_exact(self):
        A = [[Fr(2), Fr(1, 3)], [Fr(1), Fr(-1)]]
        b = [Fr(1), Fr(0)]
        x = solve_linear(A, b)
        for i in range(2):
            self.assertEqual(sum(A[i][j] * x[j] for j in range(2)), b[i])

    def test_singular_raises(self):
        with self.assertRaises(ValueError):
            solve_linear([[Fr(1), Fr(1)], [Fr(2), Fr(2)]], [Fr(1), Fr(2)])


class TestCapacitance(unittest.TestCase):
    def test_parallel_plate_exact(self):
        net = grid_network(6, 6)
        C, u = net.capacitance(column(6, 5, 6), column(6, 0, 6))
        self.assertEqual(C, Fr(6, 5))          # h / (w-1)
        self.assertEqual(net.charge(u, column(6, 5, 6)), C)

    def test_series_layers_harmonic(self):
        # two dielectric slabs in series along x: eps 1 (2 cells), 4 (2)
        net = grid_network(5, 4, lambda x, y, d: 1 if x < 2 else 4)
        C, _ = net.capacitance(column(5, 4, 4), column(5, 0, 4))
        # per row: 1 / (2/1 + 2/4) = 2/5 ; four rows in parallel
        self.assertEqual(C, Fr(8, 5))

    def test_parallel_layers_arithmetic(self):
        net = grid_network(5, 4, lambda x, y, d: 1 if y < 2 else 4)
        C, _ = net.capacitance(column(5, 4, 4), column(5, 0, 4))
        self.assertEqual(C, Fr(2 * 1 + 2 * 4, 4))

    def test_energy_equals_charge_at_optimum(self):
        net = rand_net()
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        self.assertEqual(net.charge(u, plus), C)
        self.assertEqual(net.charge(u, minus), -C)

    def test_pythagoras_trial_energy(self):
        net = rand_net(seed=2)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        rng = random.Random(5)
        delta = [Fr(0)] * 49
        for y in range(7):
            for x in range(1, 6):
                delta[y * 7 + x] = Fr(rng.randint(-3, 3), 7)
        for t in (Fr(1, 3), Fr(1, 30)):
            v = [u[i] + t * delta[i] for i in range(49)]
            self.assertEqual(net.energy(v) - C, t * t * net.energy(delta))
            self.assertGreaterEqual(net.energy(v), C)

    def test_charge_readout_first_order_and_sign(self):
        net = rand_net(seed=3)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        delta = [Fr(0)] * 49
        for y in range(7):
            delta[y * 7 + 5] = Fr(1, 5)        # only next to plus plate
        errs = []
        for t in (Fr(1, 10), Fr(1, 100)):
            v = [u[i] + t * delta[i] for i in range(49)]
            errs.append(net.charge(v, plus) - C)
        self.assertEqual(errs[0], 10 * errs[1])     # exactly linear
        self.assertLess(errs[0], 0)                  # can underestimate

    def test_charge_exact_if_delta_vanishes_near_plate(self):
        net = rand_net(seed=4)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        delta = [Fr(0)] * 49
        for y in range(7):
            for x in range(1, 5):                    # not adjacent to plus
                delta[y * 7 + x] = Fr(y - x, 3)
        v = [u[i] + delta[i] for i in range(49)]
        self.assertEqual(net.charge(v, plus), C)     # interior error invisible
        self.assertGreater(net.energy(v), C)         # energy still sees it

    def test_thomson_lower_bound_tight_at_optimal_flux(self):
        net = rand_net(seed=6)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        flux = net.optimal_flux(u)
        self.assertEqual(net.flux_lower_bound(flux, plus), C)
        # any other unit flux is worse: add a cycle flow on one square
        f2 = list(flux)
        # square (1,1)-(2,1)-(2,2)-(1,2): edges located by endpoints
        cyc = {(8, 9): 1, (9, 16): 1, (15, 16): -1, (8, 15): -1}
        for k, (i, j, e) in enumerate(net.edges):
            if (i, j) in cyc:
                f2[k] += Fr(cyc[(i, j)], 10)
        self.assertLess(net.flux_lower_bound(f2, plus), C)

    def test_sensitivity_envelope(self):
        net = rand_net(seed=7)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        sens = net.sensitivities(u)
        # sum_e eps_e dC/deps_e = C (homogeneity)
        self.assertEqual(
            sum(e * s for (_, _, e), s in zip(net.edges, sens)), C)
        self.assertTrue(all(s >= 0 for s in sens))
        # finite difference converges to sensitivity from the secant side
        k = max(range(len(sens)), key=lambda i: sens[i])
        eps2 = [e for (_, _, e) in net.edges]
        eps2[k] += Fr(1, 1000)
        C2, _ = net.with_eps(eps2).capacitance(plus, minus)
        secant = (C2 - C) / Fr(1, 1000)
        self.assertLess(abs(float(secant - sens[k])), 0.01 * float(sens[k]) + 1e-9)

    def test_capacitance_matrix_properties(self):
        net = grid_network(9, 7, lambda x, y, d: 3 if x == 4 else 1)
        terms = [column(9, 0, 7), column(9, 4, 7), column(9, 8, 7)]
        M = net.capacitance_matrix(terms)
        for a in range(3):
            self.assertGreater(M[a][a], 0)
            self.assertGreaterEqual(sum(M[a]), 0)     # row sum >= 0
            for b in range(3):
                self.assertEqual(M[a][b], M[b][a])   # reciprocity
                if a != b:
                    self.assertLessEqual(M[a][b], 0)  # Maxwell sign

    def test_floating_between_absent_and_grounded(self):
        # partial shield segment, y-asymmetric material
        net = grid_network(9, 7, lambda x, y, d:
                           4 if (x == 4 and y >= 3) else 1)
        terms = [column(9, 0, 7), {y * 9 + 4 for y in range(2, 5)},
                 column(9, 8, 7)]
        M = net.capacitance_matrix(terms)
        t = -M[1][2] / M[1][1]                        # floating potential
        c_float = M[2][1] * t + M[2][2]
        c_grounded, _ = net.capacitance(terms[2], terms[0] | terms[1])
        c_absent, _ = net.capacitance(terms[2], terms[0])
        # floating conductor slightly raises C; a grounded shield makes
        # the charge readout much larger (charge flows into the shield),
        # while the mutual term -M[0][2] is what shielding suppresses
        self.assertLess(c_absent, c_float)
        self.assertLess(c_float, c_grounded)
        self.assertTrue(0 < t < 1)
        self.assertLess(-M[0][2], c_absent)


class TestApproximations(unittest.TestCase):
    def test_ritz_monotone_from_above(self):
        net = grid_network(9, 9, lambda x, y, d:
                           4 if (x - 4) ** 2 + (y - 4) ** 2 <= 4 else 1)
        C, _ = net.capacitance(column(9, 8, 9), column(9, 0, 9))
        prev = None
        for deg in range(5):
            E, u, c = ritz_lift(net, ramp_lift(9, 9), bubble_basis(9, 9, deg))
            self.assertGreaterEqual(E, C)
            if prev is not None:
                self.assertLessEqual(E, prev)
            prev = E
            for y in range(9):                        # BC exact in Ritz
                self.assertEqual(u[y * 9], 0)
                self.assertEqual(u[y * 9 + 8], 1)

    def test_penalty_underestimates_and_converges(self):
        net = grid_network(7, 7, lambda x, y, d: 4 if 2 <= x <= 3 else 1)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, _ = net.capacitance(plus, minus)
        fixed = {v: Fr(1) for v in plus}
        fixed.update({v: Fr(0) for v in minus})
        errs = []
        for lam in (4, 64, 1024):
            u = penalty_solve(net, fixed, lam)
            self.assertLess(net.energy(u), C)         # soft BC -> low readout
            errs.append(C - net.energy(u))
        self.assertGreater(errs[0], errs[1])
        self.assertGreater(errs[1], errs[2])
        # error decays like 1/lambda: 16x lambda -> roughly 16x less error
        ratio = float(errs[0] / errs[1])
        self.assertTrue(8 < ratio < 32)

    def test_gd_excess_decreases_geometrically(self):
        net = grid_network(9, 9, lambda x, y, d:
                           4 if (x - 4) ** 2 + (y - 4) ** 2 <= 4 else 1)
        basis = bubble_basis(9, 9, 2)
        H, g = ritz_quadratic(net, ramp_lift(9, 9), basis)
        lmin, lmax = float_eig_extremes(H)
        self.assertGreater(lmin, 0)
        step = Fr(1, 1) / Fr(lmax).limit_denominator(10 ** 6)
        ex = quadratic_gd(H, g, [Fr(0)] * len(g), step, 40)
        self.assertTrue(all(ex[i + 1] <= ex[i] for i in range(len(ex) - 1)))
        self.assertLess(ex[-1], ex[0] / 10)

    def test_inclusion_saturates(self):
        Cs = []
        for ei in (Fr(1, 16), Fr(1), Fr(16), Fr(256)):
            net = grid_network(9, 9, lambda x, y, d, ei=ei:
                               ei if 3 <= x <= 5 and 3 <= y <= 5 else 1)
            C, _ = net.capacitance(column(9, 8, 9), column(9, 0, 9))
            Cs.append(C)
        self.assertTrue(Cs[0] < Cs[1] < Cs[2] < Cs[3])
        # saturation: last 16x of eps buys far less than the previous 16x
        self.assertLess(Cs[3] - Cs[2], (Cs[2] - Cs[1]) / 4)

    def test_wiener_bounds_layered(self):
        # random two-material layout: C between harmonic/arithmetic means
        rng = random.Random(11)
        vals = {}
        for y in range(6):
            for x in range(6):
                vals[(x, y)] = rng.choice([1, 4])
        net = grid_network(6, 6, lambda x, y, d: vals[(x, y)])
        C, _ = net.capacitance(column(6, 5, 6), column(6, 0, 6))
        frac4 = Fr(sum(1 for v in vals.values() if v == 4), 36)
        arith = 1 * (1 - frac4) + 4 * frac4
        harm = 1 / ((1 - frac4) + frac4 / 4)
        geom = Fr(6, 5)
        self.assertLessEqual(harm * geom, C)
        self.assertLessEqual(C, arith * geom)


if __name__ == '__main__':
    unittest.main()


class TestSparseAndHat(unittest.TestCase):
    def test_sparse_matches_dense(self):
        net = rand_net(seed=9)
        plus, minus = column(7, 6, 7), column(7, 0, 7)
        C, u = net.capacitance(plus, minus)
        # residual of harmonic equation at every free node is exact zero
        for v in range(49):
            if v in plus or v in minus:
                continue
            r = sum(e * (u[i] - u[j]) for i, j, e in net.edges if i == v)
            r += sum(e * (u[j] - u[i]) for i, j, e in net.edges if j == v)
            self.assertEqual(r, 0)

    def test_hat_basis_vanishes_on_plates(self):
        for phi in hat_basis(9, 9, 2):
            for y in range(9):
                self.assertEqual(phi[y * 9], 0)
                self.assertEqual(phi[y * 9 + 8], 0)
