// V28's first fit. The model and its reasons: ionis-devel, planning/V28-FIRST-FIT.md.
// Rows are sorted by receiver-cycle: one receiver, one 2-minute cycle, all the stations it could have heard.
functions {
  // Each value leans on the one before it, where `follows` says so: z = r * before + sqrt(1 - r^2) * s * raw, else s * raw.
  vector chain(vector raw, data array[] int follows, real r, real s);
  // Every receiver-cycle's log density, with its derivatives written out by hand: rows.hpp. tests/test_m3_first_fit.py checks both.
  real rows(data array[] int from, data array[] int rx, data array[] int ver, data array[] int rx_hour, data array[] int cell, data array[] int tx, data array[] int day, data array[] int path_block,
            data array[] int decoded, data vector y, data vector base, vector at_cell, vector g_tx, vector g_rx, vector w, vector z, vector e, vector theta, vector lp, vector lq, real sigma, real width);
}
data {
  int<lower=1> N, C, I, J, K, D, V, RH, PB, M, B;     // rows, receiver-cycles, stations, receivers, paths, days, decoder versions, receiver-hours, path-blocks, cells (path and hour of day), columns of X
  array[C + 1] int from;
  array[C] int<lower=1> rx, ver, rx_hour;
  array[N] int<lower=1> cell, tx, day, path_block;
  array[N] int<lower=0, upper=1> decoded;
  vector[N] y, base;                                  // SNR reported; power - free space loss - noise reading, about its usual value
  matrix[M, B] X;                                     // the population curve: distance and local solar hour
  vector[B] X_sd;
  array[M] int<lower=1> cell_path;
  matrix[M, 4] H;                                     // the path's own two harmonics
  array[RH] int<lower=0, upper=1> rh_follows;         // whether the line before is the same receiver, the hour before
  array[PB] int<lower=0, upper=1> pb_follows;
}
parameters {
  real level;
  vector[B] beta_raw;
  sum_to_zero_vector[I] g_tx;
  sum_to_zero_vector[J] g_rx;
  vector[K] u_raw;
  matrix[K, 4] v_raw;
  sum_to_zero_vector[D] w_raw;
  vector[PB] z_raw;
  vector[RH] e_raw;
  real<lower=0> s_u, s_v, s_w, s_z, s_e, sigma, width_raw;
  real<lower=0, upper=1> r_z, r_e;
  vector[V] theta;
  vector[J] p_raw, q_raw;
}
transformed parameters {
  vector[M] at_cell = level + X * (X_sd .* beta_raw) + s_u * u_raw[cell_path] + s_v * rows_dot_product(H, v_raw[cell_path]);
  real width = sqrt(square(width_raw) + 1.0 / 12);    // a whole-dB report adds its own spread
}
model {
  vector[PB] z = chain(z_raw, pb_follows, r_z, s_z);
  vector[RH] e = chain(e_raw, rh_follows, r_e, s_e);
  vector[J] lp = -3 + p_raw, lq = -5 + q_raw;
  level ~ normal(0, 30);
  beta_raw ~ std_normal();
  g_tx ~ normal(0, 5);
  g_rx ~ normal(0, 8);
  u_raw ~ std_normal();
  to_vector(v_raw) ~ std_normal();
  w_raw ~ std_normal();
  z_raw ~ std_normal();
  e_raw ~ std_normal();
  s_u ~ normal(0, 8);
  s_v ~ normal(0, 5);
  s_w ~ normal(0, 3);
  s_z ~ normal(0, 8);
  s_e ~ normal(0, 2);
  sigma ~ normal(0, 6);
  width_raw ~ normal(0, 2);
  r_z ~ beta(2, 2);
  r_e ~ beta(2, 2);
  theta ~ normal(-29, 2);
  p_raw ~ std_normal();
  q_raw ~ std_normal();
  target += rows(from, rx, ver, rx_hour, cell, tx, day, path_block, decoded, y, base, at_cell, g_tx, g_rx, s_w * w_raw, z, e, theta, lp, lq, sigma, width);
}
generated quantities {
  vector[J] p = inv_logit(-3 + p_raw), q = inv_logit(-5 + q_raw);
}
