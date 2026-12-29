// Exact critical-point calculations for the seeds in section 3.2.4.
// euler.py supplies the equations, and optionally the linear projection w.
// No expected dimension, polynomial or sample selection is supplied.
//
// stdin: number of variables, number of equations, projection flag (0 or 1).
// Each equation and the optional projection start with a term count. A term
// gives its exponent vector followed by the length and descending coefficients
// of a polynomial in the slice parameter t. Evaluate at start <= t < stop.
// stdout: t, quotient dimension d and, for a cyclic projection, the d remaining
// coefficients of the monic polynomial of w in descending order. "t drop"
// denotes an uncertified or noncyclic sample. Unresolved counts are errors.
#include <algorithm>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Vec = std::vector<int>;
using Row = std::vector<std::pair<int, int>>;  // column index, nonzero residue
using Matrix = std::vector<Vec>;
constexpr int P = 32003;

int inverse(int x) {
    int y = 1;
    for (int e = P - 2; e; e /= 2, x = x * x % P)
        if (e & 1) y = y * x % P;
    return y;
}

// Graded monomial list. For a degree bound D, the first size[D-1] columns
// can be multiplied by any variable without exceeding the bound.
struct Columns {
    Matrix mon, times;
    std::map<Vec, int> index;
    Vec size;

    void generate(Vec &a, int i, int remaining) {
        if (i == 0) {
            a[0] = remaining;
            index[a] = static_cast<int>(mon.size());
            mon.push_back(a);
            return;
        }
        for (a[i] = remaining; a[i] >= 0; --a[i])
            generate(a, i - 1, remaining - a[i]);
    }

    Columns(int n, int limit) : times(n) {
        Vec a(n);
        for (int d = 0; d <= limit; ++d) {
            generate(a, n - 1, d);
            size.push_back(static_cast<int>(mon.size()));
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < size[limit - 1]; ++j) {
                a = mon[j];
                ++a[i];
                times[i].push_back(index.at(a));
            }
    }
};

int read_int(int lo, int hi) {
    int value;
    if (!(std::cin >> value) || value < lo || value > hi)
        throw std::runtime_error("invalid or missing input integer");
    return value;
}

using Polynomial = std::vector<std::pair<int, Vec>>;
Polynomial read_polynomial(const Columns &cols) {
    Polynomial poly;
    for (int terms = read_int(0, cols.size[3]); terms; --terms) {
        Vec powers(cols.times.size());
        for (int &e : powers) e = read_int(0, 3);
        if (std::accumulate(powers.begin(), powers.end(), 0) > 3)
            throw std::runtime_error("equation exceeds degree three");
        Vec coeffs(read_int(1, P));
        for (int &x : coeffs) x = read_int(0, P - 1);
        poly.emplace_back(cols.index.at(powers), std::move(coeffs));
    }
    return poly;
}

Row evaluate(const Polynomial &poly, int t) {
    Row r;
    for (const auto &[j, coefficients] : poly) {
        int x = 0;
        for (int a : coefficients) x = (x * t + a) % P;
        if (x) r.emplace_back(j, x);
    }
    return r;
}

// Each pivot expresses one monomial in terms of smaller columns modulo
// the ideal. Multiply every new pivot below the degree bound by all variables.
// This also propagates relations whose degree fell during elimination.
std::vector<Row> relations(const Columns &cols, int d, const std::vector<Row> &eqs) {
    const int N = cols.size[d];
    std::vector<Row> pivots(N);
    Vec queue;
    // At most N products of residues contribute to any entry before reduction.
    // N <= binom(8+6,6) = 3003, so 64-bit accumulators suffice.
    std::vector<long long> a(N);
    auto insert = [&](const Row &row, int variable) {
        std::fill(a.begin(), a.end(), 0);
        int highest = -1;
        for (auto [j, x] : row) {
            int k = variable < 0 ? j : cols.times[variable][j];
            a[k] += x;
            highest = std::max(highest, k);
        }
        for (int j = highest; j >= 0; --j) {
            int x = static_cast<int>(a[j] % P);
            if (!x) continue;
            if (pivots[j].empty()) {
                int b = inverse(x);
                for (int k = 0; k <= j; ++k) {
                    int y = static_cast<int>(a[k] % P);
                    if (y) pivots[j].emplace_back(k, y * b % P);
                }
                if (j < cols.size[d - 1]) queue.push_back(j);
                break;
            }
            for (auto [k, y] : pivots[j]) a[k] += (P - x) * y;
        }
    };
    for (const auto &row : eqs) insert(row, -1);
    for (std::size_t j = 0; j < queue.size(); ++j)
        for (int i = 0; i < static_cast<int>(cols.times.size()); ++i)
            insert(pivots[queue[j]], i);
    return pivots;
}

void add_scaled(Vec &out, int c, const Vec &v) {
    for (std::size_t j = 0; j < out.size(); ++j)
        out[j] = (out[j] + c * v[j]) % P;
}

// Solve w^m = sum b_j w^j using the columns 1,w,...,w^m. An invertible
// first block certifies that the projection generates the entire algebra.
Vec dependence(Matrix &a) {
    int m = static_cast<int>(a.size());
    for (int j = 0; j < m; ++j) {
        int h = j;
        while (h < m && !a[h][j]) ++h;
        if (h == m) return {};
        std::swap(a[j], a[h]);
        int c = inverse(a[j][j]);
        for (int k = j; k <= m; ++k) a[j][k] = a[j][k] * c % P;
        for (int i = 0; i < m; ++i) {
            if (i == j || !a[i][j]) continue;
            int x = P - a[i][j];
            for (int k = j; k <= m; ++k) a[i][k] = (a[i][k] + x * a[j][k]) % P;
        }
    }
    Vec coeffs;
    for (int j = m - 1; j >= 0; --j) coeffs.push_back((P - a[j][m]) % P);
    return coeffs;
}

// The unpivoted columns span the quotient if their products by all
// variables reduce back into this span. To certify independence, construct
// commuting multiplication operators satisfying the generators, then check
// that the proposed basis monomials acting on 1 recover the coordinate basis.
Vec solve(const Columns &cols, const std::vector<Row> &eqs, const Row *form) {
    int n = static_cast<int>(cols.times.size());
    for (int d = 3; d < static_cast<int>(cols.size.size()); ++d) {
        auto pivots = relations(cols, d, eqs);
        Vec free;
        for (int j = 0; j < cols.size[d]; ++j)
            if (pivots[j].empty()) free.push_back(j);
        if (free.empty()) return form ? Vec{} : Vec{0};
        if (free.back() >= cols.size[d - 1]) continue;
        const int m = static_cast<int>(free.size());
        Matrix normal(cols.size[d], Vec(m));
        for (int i = 0; i < m; ++i) normal[free[i]][i] = 1;
        for (int j = 0; j < cols.size[d]; ++j)
            for (auto [k, x] : pivots[j])
                if (k != j) add_scaled(normal[j], P - x, normal[k]);

        auto column = [&](int i, int j) -> const Vec & {
            return normal[cols.times[i][free[j]]];
        };
        auto act = [&](int i, const Vec &v) {
            Vec out(m);
            for (int j = 0; j < m; ++j)
                if (v[j]) add_scaled(out, v[j], column(i, j));
            return out;
        };
        auto multiply = [&](int monomial, Vec v) {
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < cols.mon[monomial][i]; ++k) v = act(i, v);
            return v;
        };
        auto apply = [&](const Row &poly, const Vec &v) {
            Vec out(m);
            for (auto [j, x] : poly) add_scaled(out, x, multiply(j, v));
            return out;
        };
        auto certified = [&]() {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < i; ++j)
                    for (int k = 0; k < m; ++k)
                        if (act(i, column(j, k)) != act(j, column(i, k))) return false;
            for (int j : free)
                if (multiply(j, normal[0]) != normal[j]) return false;
            for (const auto &eq : eqs)
                if (apply(eq, normal[0]) != Vec(m)) return false;
            return true;
        };
        if (!certified()) continue;
        if (!form) return {m};

        // Build the matrix of w once before forming its successive powers.
        Matrix w;
        for (int j : free) w.push_back(apply(*form, normal[j]));
        Vec v = normal[0];
        Matrix powers(m, Vec(m + 1));
        for (int k = 0; k <= m; ++k) {
            Vec next(m);
            for (int j = 0; j < m; ++j) {
                powers[j][k] = v[j];
                if (v[j]) add_scaled(next, v[j], w[j]);
            }
            v.swap(next);
        }
        Vec result = dependence(powers);
        if (!result.empty()) result.insert(result.begin(), m);
        return result;
    }
    return {};
}

int endpoint(const std::string &s) {
    std::size_t used = 0;
    int k = std::stoi(s, &used);
    if (used != s.size() || k < 0 || k > P + 1)
        throw std::runtime_error("invalid sample range");
    return k;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: critical_points start stop");
        int start = endpoint(argv[1]), stop = endpoint(argv[2]);
        if (stop <= start || stop - start > P)
            throw std::runtime_error("expected a nonempty interval of distinct residues");
        int n = read_int(1, 8), count = read_int(1, 32), project = read_int(0, 1);
        Columns cols(n, project ? 5 : 6);
        std::vector<Polynomial> polys;
        for (int i = 0; i < count + project; ++i) polys.push_back(read_polynomial(cols));
        std::string extra;
        if (std::cin >> extra) throw std::runtime_error("unexpected trailing input");
        for (int t = start; t < stop; ++t) {
            std::vector<Row> eqs;
            for (int i = 0; i < count; ++i) eqs.push_back(evaluate(polys[i], t % P));
            Row form = project ? evaluate(polys.back(), t % P) : Row{};
            Vec result = solve(cols, eqs, project ? &form : nullptr);
            if (result.empty() && !project)
                throw std::runtime_error("could not certify quotient dimension through degree six");
            std::cout << t;
            if (result.empty()) std::cout << " drop";
            for (int x : result) std::cout << ' ' << x;
            std::cout << '\n';
        }
        if (!std::cout.flush()) throw std::runtime_error("failed writing results");
    } catch (const std::exception &e) {
        std::cerr << "critical_points: " << e.what() << '\n';
        return 1;
    }
}
