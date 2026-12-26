"""Exact electrostatic-energy capacitance lab (standard library only).

Model: a resistor-network / finite-difference Laplace discretisation.
Nodes carry a potential u; every edge e=(i,j) has a rational conductance
eps_e > 0 (permittivity times a geometric factor).  With electrode
potentials fixed (Dirichlet), the electrostatic energy

    E(u) = sum_e eps_e (u_i - u_j)^2

is minimised by the discrete harmonic potential u*, and for a unit
voltage difference the capacitance is exactly C = E(u*).  Any admissible
trial potential gives an upper bound C <= E(u); any unit flux gives the
Thomson lower bound C >= 1 / sum_e f_e^2 / eps_e.  All arithmetic is
exact (fractions.Fraction); linear systems are solved by Bareiss
fraction-free elimination after clearing denominators.
"""
from fractions import Fraction
from math import gcd


def F(x):
    return x if isinstance(x, Fraction) else Fraction(x)


# ---------------------------------------------------------------- solver
def solve_linear(A, b):
    """Exact solve of A x = b for rational A (list of lists), b (list)."""
    n = len(A)
    if n == 0:
        return []
    # clear denominators row by row -> integer Bareiss
    M = []
    for i in range(n):
        row = [F(v) for v in A[i]] + [F(b[i])]
        den = 1
        for v in row:
            den = den * v.denominator // gcd(den, v.denominator)
        M.append([int(v * den) for v in row])
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            piv = next((r for r in range(k + 1, n) if M[r][k] != 0), None)
            if piv is None:
                raise ValueError("singular system")
            M[k], M[piv] = M[piv], M[k]
        for i in range(k + 1, n):
            for j in range(k + 1, n + 1):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
            M[i][k] = 0
        prev = M[k][k]
        if prev == 0:
            raise ValueError("singular system")
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        s = Fraction(M[i][n]) - sum(M[i][j] * x[j] for j in range(i + 1, n))
        if M[i][i] == 0:
            raise ValueError("singular system")
        x[i] = s / M[i][i]
    return x


def solve_sparse(rows, b):
    """Exact solve for a symmetric positive definite sparse system.

    rows: list of dicts {column: Fraction}.  Gaussian elimination with
    minimum-degree diagonal pivoting; fill-in stays small on grids, so
    refined meshes remain exactly solvable.
    """
    n = len(rows)
    A = [dict(r) for r in rows]
    rhs = [F(v) for v in b]
    alive = set(range(n))
    order = []
    elim = {}          # pivot -> (row snapshot, rhs) for back substitution
    while alive:
        p = min(alive, key=lambda v: len(A[v]))
        if A[p].get(p, 0) == 0:
            raise ValueError("singular system")
        order.append(p)
        elim[p] = (dict(A[p]), rhs[p])
        piv = A[p][p]
        neighbours = [j for j in A[p] if j != p and j in alive]
        for i in neighbours:
            factor = A[i][p] / piv
            for j, val in A[p].items():
                if j == p:
                    continue
                nv = A[i].get(j, Fraction(0)) - factor * val
                if nv == 0:
                    A[i].pop(j, None)
                else:
                    A[i][j] = nv
            A[i].pop(p, None)
            rhs[i] -= factor * rhs[p]
        alive.discard(p)
    x = [Fraction(0)] * n
    for p in reversed(order):
        row, val = elim[p]
        s = val - sum(c * x[j] for j, c in row.items() if j != p)
        x[p] = s / row[p]
    return x


# ---------------------------------------------------------------- network
class Network:
    """Nodes 0..n-1, edges [(i, j, eps)] with eps a positive Fraction."""

    def __init__(self, n, edges):
        self.n = n
        self.edges = [(i, j, F(e)) for (i, j, e) in edges]
        for i, j, e in self.edges:
            if e <= 0:
                raise ValueError("conductance must be positive")
            if not (0 <= i < n and 0 <= j < n) or i == j:
                raise ValueError("bad edge")

    def energy(self, u):
        return sum(e * (u[i] - u[j]) ** 2 for i, j, e in self.edges)

    def charge(self, u, terminal):
        """Net charge leaving `terminal` (set of nodes) into the network."""
        q = Fraction(0)
        for i, j, e in self.edges:
            if i in terminal and j not in terminal:
                q += e * (u[i] - u[j])
            elif j in terminal and i not in terminal:
                q += e * (u[j] - u[i])
        return q

    def stiffness(self, nodes):
        """Stiffness submatrix on `nodes` (order preserved)."""
        idx = {v: k for k, v in enumerate(nodes)}
        A = [[Fraction(0)] * len(nodes) for _ in nodes]
        for i, j, e in self.edges:
            if i in idx:
                A[idx[i]][idx[i]] += e
                if j in idx:
                    A[idx[i]][idx[j]] -= e
            if j in idx:
                A[idx[j]][idx[j]] += e
                if i in idx:
                    A[idx[j]][idx[i]] -= e
        return A

    def solve_dirichlet(self, fixed):
        """Harmonic potential with u[v] = fixed[v] on the fixed nodes."""
        free = [v for v in range(self.n) if v not in fixed]
        u = [Fraction(0)] * self.n
        for v, val in fixed.items():
            u[v] = F(val)
        if not free:
            return u
        idx = {v: k for k, v in enumerate(free)}
        rows = [dict() for _ in free]
        b = [Fraction(0)] * len(free)
        for i, j, e in self.edges:
            if i in idx:
                rows[idx[i]][idx[i]] = rows[idx[i]].get(idx[i], Fraction(0)) + e
                if j in idx:
                    rows[idx[i]][idx[j]] = rows[idx[i]].get(idx[j], Fraction(0)) - e
                elif j in fixed:
                    b[idx[i]] += e * u[j]
            if j in idx:
                rows[idx[j]][idx[j]] = rows[idx[j]].get(idx[j], Fraction(0)) + e
                if i in idx:
                    rows[idx[j]][idx[i]] = rows[idx[j]].get(idx[i], Fraction(0)) - e
                elif i in fixed:
                    b[idx[j]] += e * u[i]
        sol = solve_sparse(rows, b)
        for v, val in zip(free, sol):
            u[v] = val
        return u

    def capacitance(self, plus, minus):
        """C between terminal sets plus (u=1) and minus (u=0): C = E(u*)."""
        fixed = {v: Fraction(1) for v in plus}
        fixed.update({v: Fraction(0) for v in minus})
        u = self.solve_dirichlet(fixed)
        return self.energy(u), u

    def optimal_flux(self, u):
        """Edge fluxes f_e = eps_e (u_i - u_j), oriented i -> j."""
        return [e * (u[i] - u[j]) for i, j, e in self.edges]

    def flux_lower_bound(self, flux, plus):
        """Thomson bound: (net outflow from plus)^2 / sum f^2/eps <= C."""
        outflow = Fraction(0)
        for (i, j, e), f in zip(self.edges, flux):
            if i in plus and j not in plus:
                outflow += f
            elif j in plus and i not in plus:
                outflow -= f
        denom = sum(f * f / e for (_, _, e), f in zip(self.edges, flux))
        if denom == 0:
            return Fraction(0)
        return outflow * outflow / denom

    def capacitance_matrix(self, terminals):
        """Maxwell capacitance matrix: Q_a = sum_b M[a][b] V_b.

        terminals: list of disjoint node sets.  Column b solves with
        terminal b at unit potential and every other terminal grounded.
        """
        k = len(terminals)
        M = [[Fraction(0)] * k for _ in range(k)]
        for b in range(k):
            fixed = {}
            for a in range(k):
                for v in terminals[a]:
                    fixed[v] = Fraction(1 if a == b else 0)
            u = self.solve_dirichlet(fixed)
            for a in range(k):
                M[a][b] = self.charge(u, terminals[a])
        return M

    def sensitivities(self, u):
        """dC/d eps_e = (u_i - u_j)^2 (envelope theorem), per edge."""
        return [(u[i] - u[j]) ** 2 for i, j, _ in self.edges]

    def with_eps(self, new_eps):
        return Network(self.n, [(i, j, e) for (i, j, _), e in
                                 zip(self.edges, new_eps)])


def grid_network(w, h, eps_fn=None):
    """w x h node grid; eps_fn(i, j, direction) gives edge conductance.

    Node (x, y) has index y*w + x.  direction is 'x' (right) or 'y' (up),
    evaluated at the edge's tail node.
    """
    edges = []
    for y in range(h):
        for x in range(w):
            v = y * w + x
            if x + 1 < w:
                e = eps_fn(x, y, 'x') if eps_fn else 1
                edges.append((v, v + 1, e))
            if y + 1 < h:
                e = eps_fn(x, y, 'y') if eps_fn else 1
                edges.append((v, v + w, e))
    return Network(w * h, edges)


def column(w, x, h):
    return {y * w + x for y in range(h)}


def row(w, y):
    return {y * w + x for x in range(w)}


# ------------------------------------------------------- Ritz / penalty
def ritz(net, fixed, basis):
    """Minimise E(u0 + sum c_k phi_k) exactly; basis vectors vanish on
    fixed nodes, u0 is any lift of the boundary values.

    Returns (energy, u, coeffs).  The result overestimates C.
    """
    u0 = [Fraction(0)] * net.n
    for v, val in fixed.items():
        u0[v] = F(val)
    # smooth lift: harmonic extension is the answer itself, so callers
    # pass basis + a crude lift through `lift` in ritz_lift instead.
    return ritz_lift(net, u0, basis)


def ritz_lift(net, u0, basis):
    k = len(basis)
    if k == 0:
        return net.energy(u0), list(u0), []
    # E(u0 + Bc) = E(u0) + 2 c.g + c^T H c with H, g from edge sums
    H = [[Fraction(0)] * k for _ in range(k)]
    g = [Fraction(0)] * k
    for (i, j, e) in net.edges:
        d0 = u0[i] - u0[j]
        d = [phi[i] - phi[j] for phi in basis]
        for a in range(k):
            g[a] += e * d0 * d[a]
            for b in range(k):
                H[a][b] += e * d[a] * d[b]
    coeffs = solve_linear(H, [-v for v in g])
    u = [u0[v] + sum(coeffs[a] * basis[a][v] for a in range(k))
         for v in range(net.n)]
    return net.energy(u), u, coeffs


def penalty_solve(net, fixed, lam):
    """Minimise E(u) + lam * sum_{fixed} (u_v - val_v)^2 over all u.

    Soft boundary enforcement, as a neural operator with a penalty loss
    would produce.  Returns u.
    """
    lam = F(lam)
    rows = [dict() for _ in range(net.n)]
    b = [Fraction(0)] * net.n
    for i, j, e in net.edges:
        rows[i][i] = rows[i].get(i, Fraction(0)) + e
        rows[j][j] = rows[j].get(j, Fraction(0)) + e
        rows[i][j] = rows[i].get(j, Fraction(0)) - e
        rows[j][i] = rows[j].get(i, Fraction(0)) - e
    for v, val in fixed.items():
        rows[v][v] = rows[v].get(v, Fraction(0)) + lam
        b[v] += lam * F(val)
    return solve_sparse(rows, b)


def bubble_basis(w, h, max_deg):
    """Polynomial bubble basis on a w x h grid vanishing at x=0 and x=w-1.

    phi_{a,b}(x,y) = X(1-X) X^a Y^b with X = x/(w-1), Y = y/(h-1),
    a + b <= max_deg.  Nested in max_deg.
    """
    basis = []
    for deg in range(max_deg + 1):
        for a in range(deg + 1):
            b = deg - a
            phi = []
            for y in range(h):
                for x in range(w):
                    X = Fraction(x, w - 1)
                    Y = Fraction(y, h - 1) if h > 1 else Fraction(0)
                    phi.append(X * (1 - X) * X ** a * Y ** b)
            basis.append(phi)
    return basis


def ramp_lift(w, h):
    """Linear ramp u = x/(w-1): the crudest admissible trial potential."""
    return [Fraction(x, w - 1) for y in range(h) for x in range(w)]


# ------------------------------------------------------- training (GD)
def quadratic_gd(H, g, c0, step, steps):
    """Exact gradient descent on  c^T H c + 2 g^T c  (constant omitted).

    Returns list of excess values f(c_t) - f(c*) as Fractions, where
    c* = -H^{-1} g is computed exactly.
    """
    k = len(g)
    c_star = solve_linear(H, [-v for v in g])
    c = list(c0)
    step = F(step)
    out = []
    for _ in range(steps + 1):
        d = [c[i] - c_star[i] for i in range(k)]
        excess = sum(d[i] * H[i][j] * d[j] for i in range(k) for j in range(k))
        out.append(excess)
        grad = [2 * (sum(H[i][j] * c[j] for j in range(k)) + g[i])
                for i in range(k)]
        c = [c[i] - step * grad[i] for i in range(k)]
    return out


def ritz_quadratic(net, u0, basis):
    """(H, g) of E(u0 + Bc) = E(u0) + 2 g.c + c^T H c."""
    k = len(basis)
    H = [[Fraction(0)] * k for _ in range(k)]
    g = [Fraction(0)] * k
    for (i, j, e) in net.edges:
        d0 = u0[i] - u0[j]
        d = [phi[i] - phi[j] for phi in basis]
        for a in range(k):
            g[a] += e * d0 * d[a]
            for b in range(k):
                H[a][b] += e * d[a] * d[b]
    return H, g


def float_eig_extremes(H, iters=400):
    """(lambda_min, lambda_max) of a symmetric Fraction matrix, float
    power / inverse-power iteration (reporting only, not exact)."""
    import random
    k = len(H)
    A = [[float(H[i][j]) for j in range(k)] for i in range(k)]
    rng = random.Random(7)

    def power(mat):
        v = [rng.uniform(-1, 1) for _ in range(k)]
        lam = 0.0
        for _ in range(iters):
            w = [sum(mat[i][j] * v[j] for j in range(k)) for i in range(k)]
            norm = max(abs(t) for t in w) or 1.0
            v = [t / norm for t in w]
            lam = norm
        # Rayleigh quotient sign
        Av = [sum(mat[i][j] * v[j] for j in range(k)) for i in range(k)]
        rq = sum(v[i] * Av[i] for i in range(k)) / sum(t * t for t in v)
        return rq

    lam_max = power(A)
    # inverse power via exact solves each step would be slow; shift instead
    shift = lam_max * 1.0001 + 1e-9
    B = [[(shift if i == j else 0.0) - A[i][j] for j in range(k)]
         for i in range(k)]
    lam_min = shift - power(B)
    return lam_min, lam_max


def hat_basis(w, h, step):
    """Tensor-product tent (hat) basis on coarse nodes every `step` cells,
    vanishing at x=0 and x=w-1 (plate columns).  Local support, unlike
    the global polynomial bubbles: far better conditioned."""
    basis = []
    for cy in range(0, h, step):
        for cx in range(step, w - 1, step):
            phi = []
            for y in range(h):
                for x in range(w):
                    tx = max(Fraction(0), 1 - Fraction(abs(x - cx), step))
                    ty = max(Fraction(0), 1 - Fraction(abs(y - cy), step))
                    phi.append(tx * ty)
            basis.append(phi)
    return basis
