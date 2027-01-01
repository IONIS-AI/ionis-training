// The log density of every receiver-cycle, and its derivatives. For one row, with expected SNR m:
//   decoded at y:  log(1 - p) + log normal(y | m, sigma) + log Phi((y - theta) / width)
//   not decoded:   log[p + (1 - p) Phi((theta - m) / both)],  both^2 = sigma^2 + width^2
// and for a cycle: log(1 - q) + sum when something was decoded, log[q + (1 - q) exp(sum)] when nothing was.
#pragma once
#include <stan/math/rev.hpp>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <algorithm>
#include <cmath>
#include <ostream>
#include <vector>

namespace ionis {
using Ints = std::vector<int>;
using Values = Eigen::VectorXd;

struct Part {                                                     // one share of the cycles: the sum and its derivatives
  double total = 0, sigma = 0, width = 0;
  Values cell, tx, rx, w, z, e, theta, lp, lq;
};

inline double phi(double x) { return 0.3989422804014327 * std::exp(-0.5 * x * x); }

inline void log_Phi(double x, double& value, double& slope) {     // log Phi and its derivative
  if (x > -35) {
    const double P = 0.5 * std::erfc(-x * 0.7071067811865476);
    value = std::log(P);
    slope = phi(x) / P;
  } else {
    const double s = 1 - 1 / (x * x);
    value = -0.5 * x * x - 0.9189385332046727 - std::log(-x) + std::log(s);
    slope = -x / s;
  }
}
}  // namespace ionis

template <typename A, typename B, typename D, typename E, typename G, typename H, typename K, typename L, typename M, typename P, typename Q>
inline stan::return_type_t<A, B, D, E, G, H, K, L, M, P, Q> rows(const ionis::Ints& from, const ionis::Ints& rx, const ionis::Ints& ver, const ionis::Ints& rx_hour, const ionis::Ints& cell, const ionis::Ints& tx, const ionis::Ints& day,
                            const ionis::Ints& path_block, const ionis::Ints& decoded, const Eigen::Map<Eigen::VectorXd>& y, const Eigen::Map<Eigen::VectorXd>& base, const A& at_cell, const B& g_tx, const D& g_rx, const E& w, const G& z, const H& e, const K& theta_, const L& lp, const M& lq, const P& sigma_, const Q& width_, std::ostream* messages) {
  if constexpr (!stan::is_var<stan::return_type_t<A, B, D, E, G, H, K, L, M, P, Q>>::value) {                                     // only the value is asked for
    stan::math::nested_rev_autodiff nested;
    return rows(from, rx, ver, rx_hour, cell, tx, day, path_block, decoded, y, base, Eigen::Matrix<stan::math::var, -1, 1>(at_cell.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(g_tx.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(g_rx.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(w.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(z.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(e.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(theta_.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(lp.template cast<stan::math::var>()), Eigen::Matrix<stan::math::var, -1, 1>(lq.template cast<stan::math::var>()), stan::math::var(sigma_), stan::math::var(width_), messages).val();
  } else {
  using namespace ionis;
  using stan::arena_t;
  using stan::math::var;
  using Vars = Eigen::Matrix<var, -1, 1>;
  arena_t<Vars> v_cell = at_cell, v_tx = g_tx, v_rx = g_rx, v_w = w, v_z = z, v_e = e, v_theta = theta_,
                v_lp = lp, v_lq = lq;
  var v_sigma = sigma_, v_width = width_;
  const Values c_ = v_cell.val(), t_ = v_tx.val(), r_ = v_rx.val(), w_ = v_w.val(), z_ = v_z.val(), e_ = v_e.val(), th_ = v_theta.val(), lp_ = v_lp.val(), lq_ = v_lq.val();
  const double sigma = v_sigma.val(), width = v_width.val(), both = std::sqrt(sigma * sigma + width * width), log_sigma = std::log(sigma);
  const int C = rx.size(), shares = std::min(C, 16);
  std::vector<Part> parts(shares);

  tbb::this_task_arena::isolate([&] {
    tbb::parallel_for(0, shares, [&](int s) {
      Part& g = parts[s];
      for (auto [to, like] : {std::pair<Values*, const Values*>{&g.cell, &c_}, {&g.tx, &t_}, {&g.rx, &r_}, {&g.w, &w_}, {&g.z, &z_}, {&g.e, &e_}, {&g.theta, &th_}, {&g.lp, &lp_}, {&g.lq, &lq_}})
        *to = Values::Zero(like->size());
      std::vector<double> dm;
      for (int c = (long long)C * s / shares; c < (long long)C * (s + 1) / shares; ++c) {
        const int j = rx[c] - 1, h = rx_hour[c] - 1, v = ver[c] - 1, first = from[c] - 1, last = from[c + 1] - 1;
        const double p = 1 / (1 + std::exp(-lp_[j])), log_ok = std::log1p(-p), q = 1 / (1 + std::exp(-lq_[j])), at = r_[j] - e_[h], theta = th_[v];
        double sum = 0, d_sigma = 0, d_width = 0, d_theta = 0, d_lp = 0, d_all = 0;
        bool any = false;
        dm.assign(last - first, 0);
        for (int n = first; n < last; ++n) {
          const double m = base[n] - c_[cell[n] - 1] + t_[tx[n] - 1] + at - w_[day[n] - 1] - z_[path_block[n] - 1];
          double d;
          if (decoded[n]) {
            any = true;
            const double r = (y[n] - m) / sigma, a = (y[n] - theta) / width;
            double lP, hz;
            log_Phi(a, lP, hz);
            sum += log_ok - 0.5 * r * r - log_sigma + lP;
            d = r / sigma;
            d_sigma += (r * r - 1) / sigma;
            d_theta -= hz / width;
            d_width -= hz * a / width;
            d_lp -= p;
          } else {
            const double b = (theta - m) / both, F = 0.5 * std::erfc(-b * 0.7071067811865476), chance = p + (1 - p) * F, k = (1 - p) * phi(b) / both / chance;
            sum += std::log(chance);
            d = -k;
            d_theta += k;
            d_sigma -= k * b * sigma / both;
            d_width -= k * b * width / both;
            d_lp += p * (1 - p) * (1 - F) / chance;
          }
          dm[n - first] = d;
          d_all += d;
        }
        double weight = 1;
        if (any) {
          g.total += std::log1p(-q) + sum;
          g.lq[j] -= q;
        } else {
          const double S = std::exp(sum), chance = q + (1 - q) * S;
          g.total += std::log(chance);
          weight = (1 - q) * S / chance;
          g.lq[j] += q * (1 - q) * (1 - S) / chance;
        }
        for (int n = first; n < last; ++n) {
          const double d = weight * dm[n - first];
          g.cell[cell[n] - 1] -= d;
          g.tx[tx[n] - 1] += d;
          g.w[day[n] - 1] -= d;
          g.z[path_block[n] - 1] -= d;
        }
        g.rx[j] += weight * d_all;
        g.e[h] -= weight * d_all;
        g.theta[v] += weight * d_theta;
        g.lp[j] += weight * d_lp;
        g.sigma += weight * d_sigma;
        g.width += weight * d_width;
      }
    });
  });

  for (int s = 1; s < shares; ++s) {
    Part &a = parts[0], &b = parts[s];
    a.total += b.total, a.sigma += b.sigma, a.width += b.width;
    a.cell += b.cell, a.tx += b.tx, a.rx += b.rx, a.w += b.w, a.z += b.z, a.e += b.e, a.theta += b.theta, a.lp += b.lp, a.lq += b.lq;
  }
  const Part& g = parts[0];
  arena_t<Values> g1 = g.cell, g2 = g.tx, g3 = g.rx, g4 = g.w, g5 = g.z, g6 = g.e, g7 = g.theta, g8 = g.lp, g9 = g.lq;
  const double gs = g.sigma, gw = g.width;
  return stan::math::make_callback_var(g.total, [=](auto& out) mutable {
    const double k = out.adj();
    v_cell.adj() += k * g1, v_tx.adj() += k * g2, v_rx.adj() += k * g3, v_w.adj() += k * g4, v_z.adj() += k * g5, v_e.adj() += k * g6, v_theta.adj() += k * g7, v_lp.adj() += k * g8, v_lq.adj() += k * g9;
    v_sigma.adj() += k * gs, v_width.adj() += k * gw;
  });
  }
}

template <typename A, typename B, typename D>
inline Eigen::Matrix<stan::return_type_t<A, B, D>, -1, 1> chain(const A& raw_, const std::vector<int>& follows, const B& r_, const D& s_, std::ostream*) {
  const Eigen::VectorXd raw = stan::math::value_of(stan::math::to_ref(raw_));
  const double r = stan::math::value_of(r_), s = stan::math::value_of(s_), a = std::sqrt(1 - r * r);
  const int N = raw.size();
  Eigen::VectorXd z(N);
  for (int n = 0; n < N; ++n) z[n] = follows[n] ? r * z[n - 1] + a * s * raw[n] : s * raw[n];
  if constexpr (!stan::is_var<stan::return_type_t<A, B, D>>::value) {
    return z;
  } else {
    using stan::math::var;
    stan::arena_t<Eigen::Matrix<var, -1, 1>> in = raw_.template cast<var>(), out = z.template cast<var>();
    stan::arena_t<Eigen::VectorXd> x = raw;
    stan::arena_t<std::vector<int>> f(follows.begin(), follows.end());
    var vr = r_, vs = s_;
    stan::math::reverse_pass_callback([=]() mutable {
      double before = 0, dr = 0, ds = 0;                          // what the next value passes back
      for (int n = N - 1; n >= 0; --n) {
        const double d = out.coeff(n).adj() + before;
        if (f[n]) {
          in.coeffRef(n).adj() += a * s * d;
          dr += d * (out.coeff(n - 1).val() - r / a * s * x[n]);
          ds += d * a * x[n];
          before = r * d;
        } else {
          in.coeffRef(n).adj() += s * d;
          ds += d * x[n];
          before = 0;
        }
      }
      vr.adj() += dr;
      vs.adj() += ds;
    });
    return out;
  }
}
