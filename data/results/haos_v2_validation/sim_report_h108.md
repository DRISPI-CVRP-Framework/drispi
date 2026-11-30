# HAOS v2 synthetic test: criteria at horizon 108

L1 lead: share of S2 replicates where route leads. L2: minimum median Spearman on wheels with spread above sigma. L3: gain over uniform as a share of the best-uniform gap (S1). L4: S0 max top-arm ratio, and mean seed TV in S1 against S0. L5: drop in k-wheel lead rate from 7 to 10 arms (pp). S4: share of replicates where route leads at the end of the reversal scenario. S3x2/S3x4: L3 gain with spreads times 2 and 4. trunc: floor-truncated share of credits in S1.

| rule | sigma | L1 | L2 | L3 | L4 S0 | TV S1/S0 | L5 | S4 | S2lo | S3x2 | S3x4 | trunc | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.037 | 0.58 | 0.00 | 0.11 | 1.86 | 0.269/0.263 | 9 | 0.52 |  |  |  | 0.00 | does not learn |
| v1 | 0.052 | 0.62 | 0.00 | 0.11 | 1.88 | 0.270/0.263 | 11 | 0.51 |  |  |  | 0.00 | does not learn |
| v1 | 0.1 | 0.68 | 0.00 | 0.11 | 1.89 | 0.273/0.269 | 11 | 0.53 |  |  |  | 0.00 | does not learn |
| v1 | 0.21 | 0.69 | n/a | 0.09 | 1.99 | 0.295/0.290 | 9 | 0.62 |  |  |  | 0.00 | does not learn |
| v1_ct | 0.037 | 0.65 | 0.00 | 0.17 | 1.38 | 0.143/0.131 | 8 | 0.50 |  |  |  | 0.00 | inconclusive |
| v1_ct | 0.052 | 0.72 | 0.00 | 0.17 | 1.38 | 0.144/0.132 | 9 | 0.50 |  |  |  | 0.00 | inconclusive |
| v1_ct | 0.1 | 0.81 | 0.00 | 0.16 | 1.41 | 0.152/0.138 | 12 | 0.55 |  |  |  | 0.00 | inconclusive |
| v1_ct | 0.21 | 0.81 | n/a | 0.14 | 1.58 | 0.201/0.179 | 17 | 0.71 |  |  |  | 0.00 | does not learn |
| lin_base_add:eta=10 | 0.037 | 0.48 | 0.00 | 0.03 | 1.02 | 0.079/0.066 | 7 | 0.72 |  |  |  | 0.49 | does not learn |
| lin_base_add:eta=10 | 0.052 | 0.51 | 0.00 | 0.03 | 1.04 | 0.080/0.067 | 8 | 0.71 |  |  |  | 0.49 | does not learn |
| lin_base_add:eta=10 | 0.1 | 0.55 | 0.00 | 0.04 | 1.13 | 0.086/0.074 | 6 | 0.72 |  |  |  | 0.45 | inconclusive |
| lin_base_add:eta=10 | 0.21 | 0.60 | n/a | 0.05 | 1.32 | 0.113/0.103 | 5 | 0.70 |  |  |  | 0.39 | inconclusive |
| lin_base_add:eta=30 | 0.037 | 0.60 | 0.00 | 0.10 | 1.25 | 0.178/0.147 | 12 | 0.77 |  |  |  | 0.44 | inconclusive |
| lin_base_add:eta=30 | 0.052 | 0.62 | 0.00 | 0.11 | 1.32 | 0.181/0.151 | 14 | 0.78 |  |  |  | 0.43 | inconclusive |
| lin_base_add:eta=30 | 0.1 | 0.65 | 0.00 | 0.11 | 1.53 | 0.194/0.169 | 11 | 0.77 |  |  |  | 0.40 | inconclusive |
| lin_base_add:eta=30 | 0.21 | 0.64 | n/a | 0.11 | 1.89 | 0.241/0.231 | 8 | 0.72 |  |  |  | 0.34 | does not learn |
| lin_base_add:eta=100 | 0.037 | 0.61 | 0.00 | 0.22 | 1.62 | 0.292/0.239 | 13 | 0.74 |  |  |  | 0.38 | inconclusive |
| lin_base_add:eta=100 | 0.052 | 0.63 | 0.00 | 0.22 | 1.78 | 0.299/0.248 | 13 | 0.74 |  |  |  | 0.37 | inconclusive |
| lin_base_add:eta=100 | 0.1 | 0.64 | 0.00 | 0.21 | 2.23 | 0.317/0.293 | 11 | 0.75 |  |  |  | 0.35 | does not learn |
| lin_base_add:eta=100 | 0.21 | 0.65 | n/a | 0.18 | 2.81 | 0.377/0.378 | 10 | 0.72 |  |  |  | 0.30 | does not learn |
| rank_base_add:scale=10 | 0.037 | 0.95 | 0.00 | 0.15 | 1.43 | 0.132/0.126 | 3 | 0.95 |  |  |  | 0.36 | inconclusive |
| rank_base_add:scale=10 | 0.052 | 0.95 | 0.11 | 0.14 | 1.45 | 0.133/0.134 | 11 | 0.95 |  |  |  | 0.36 | inconclusive |
| rank_base_add:scale=10 | 0.1 | 0.88 | 0.00 | 0.11 | 1.47 | 0.136/0.140 | 16 | 0.94 |  |  |  | 0.35 | inconclusive |
| rank_base_add:scale=10 | 0.21 | 0.72 | n/a | 0.07 | 1.47 | 0.139/0.142 | 8 | 0.81 |  |  |  | 0.34 | inconclusive |
| rank_base_add:scale=30 | 0.037 | 0.93 | 0.11 | 0.30 | 2.13 | 0.258/0.276 | -0 | 0.90 |  |  |  | 0.31 | does not learn |
| rank_base_add:scale=30 | 0.052 | 0.94 | 0.08 | 0.28 | 2.22 | 0.260/0.291 | -0 | 0.92 |  |  |  | 0.30 | does not learn |
| rank_base_add:scale=30 | 0.1 | 0.89 | 0.22 | 0.23 | 2.25 | 0.277/0.304 | 13 | 0.92 |  |  |  | 0.30 | does not learn |
| rank_base_add:scale=30 | 0.21 | 0.75 | n/a | 0.14 | 2.28 | 0.294/0.308 | 8 | 0.84 |  |  |  | 0.29 | does not learn |
| rank_base_add:scale=100 | 0.037 | 0.89 | 0.11 | 0.38 | 3.14 | 0.357/0.434 | -0 | 0.88 |  |  |  | 0.28 | does not learn |
| rank_base_add:scale=100 | 0.052 | 0.90 | 0.22 | 0.36 | 3.19 | 0.355/0.450 | -1 | 0.90 |  |  |  | 0.27 | does not learn |
| rank_base_add:scale=100 | 0.1 | 0.88 | 0.11 | 0.31 | 3.29 | 0.393/0.457 | 6 | 0.91 |  |  |  | 0.26 | does not learn |
| rank_base_add:scale=100 | 0.21 | 0.74 | n/a | 0.20 | 3.32 | 0.431/0.464 | 10 | 0.84 |  |  |  | 0.25 | does not learn |
| std_exp:eta=0.1 | 0.037 | 1.00 | 0.57 | 0.13 | 1.17 | 0.064/0.070 | 0 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.1 | 0.052 | 1.00 | 0.50 | 0.13 | 1.16 | 0.064/0.068 | 2 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.1 | 0.1 | 1.00 | 0.50 | 0.10 | 1.17 | 0.066/0.067 | 14 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.1 | 0.21 | 0.92 | n/a | 0.06 | 1.17 | 0.068/0.068 | 16 | 0.99 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.037 | 0.99 | 0.40 | 0.30 | 1.45 | 0.170/0.172 | 0 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.052 | 0.99 | 0.40 | 0.28 | 1.46 | 0.171/0.173 | 0 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.1 | 0.97 | 0.40 | 0.23 | 1.48 | 0.177/0.180 | 11 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.21 | 0.88 | n/a | 0.15 | 1.53 | 0.186/0.190 | 16 | 0.97 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=1.0 | 0.037 | 0.94 | 0.30 | 0.46 | 2.21 | 0.353/0.368 | -1 | 0.98 |  |  |  | 0.00 | does not learn |
| std_exp:eta=1.0 | 0.052 | 0.94 | 0.30 | 0.45 | 2.34 | 0.359/0.382 | 1 | 0.97 |  |  |  | 0.00 | does not learn |
| std_exp:eta=1.0 | 0.1 | 0.91 | 0.30 | 0.38 | 2.54 | 0.377/0.407 | 6 | 0.97 |  |  |  | 0.00 | does not learn |
| std_exp:eta=1.0 | 0.21 | 0.82 | n/a | 0.27 | 2.84 | 0.410/0.433 | 8 | 0.92 |  |  |  | 0.00 | does not learn |
| lin_base_c4_exp:expo=0.003 | 0.037 | 0.96 | 0.37 | 0.02 | 1.06 | 0.020/0.018 | 14 | 1.00 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.003 | 0.052 | 0.96 | 0.37 | 0.02 | 1.06 | 0.020/0.018 | 14 | 1.00 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.003 | 0.1 | 0.94 | 0.50 | 0.02 | 1.07 | 0.022/0.020 | 17 | 0.99 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.003 | 0.21 | 0.91 | n/a | 0.02 | 1.09 | 0.028/0.027 | 14 | 0.98 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.037 | 0.96 | 0.37 | 0.05 | 1.21 | 0.066/0.060 | 15 | 1.00 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.052 | 0.96 | 0.37 | 0.05 | 1.21 | 0.067/0.061 | 14 | 1.00 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.1 | 0.94 | 0.40 | 0.05 | 1.23 | 0.072/0.067 | 17 | 0.99 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.21 | 0.91 | n/a | 0.05 | 1.32 | 0.092/0.089 | 14 | 0.97 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.037 | 0.95 | 0.37 | 0.15 | 1.65 | 0.187/0.176 | 18 | 0.99 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.052 | 0.94 | 0.30 | 0.15 | 1.66 | 0.188/0.179 | 16 | 0.99 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.1 | 0.94 | 0.30 | 0.14 | 1.72 | 0.200/0.193 | 16 | 0.99 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.21 | 0.89 | n/a | 0.13 | 2.00 | 0.244/0.246 | 13 | 0.96 |  |  |  | 0.00 | does not learn |
| clip_base_c4_exp:expo=0.003 | 0.037 | 0.92 | 0.30 | 0.01 | 1.06 | 0.018/0.017 | 13 | 0.98 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.003 | 0.052 | 0.92 | 0.30 | 0.01 | 1.06 | 0.018/0.017 | 14 | 0.97 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.003 | 0.1 | 0.90 | 0.30 | 0.01 | 1.06 | 0.018/0.018 | 14 | 0.97 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.003 | 0.21 | 0.86 | n/a | 0.01 | 1.07 | 0.020/0.020 | 12 | 0.95 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.037 | 0.93 | 0.30 | 0.05 | 1.21 | 0.059/0.057 | 14 | 0.98 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.052 | 0.92 | 0.30 | 0.05 | 1.21 | 0.060/0.057 | 13 | 0.98 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.1 | 0.91 | 0.30 | 0.05 | 1.20 | 0.061/0.059 | 17 | 0.97 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.21 | 0.87 | n/a | 0.04 | 1.24 | 0.068/0.066 | 12 | 0.94 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.037 | 0.92 | 0.30 | 0.14 | 1.64 | 0.176/0.171 | 16 | 0.98 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.052 | 0.91 | 0.30 | 0.14 | 1.64 | 0.177/0.171 | 14 | 0.97 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.1 | 0.90 | 0.30 | 0.13 | 1.67 | 0.182/0.174 | 14 | 0.97 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.21 | 0.86 | n/a | 0.11 | 1.78 | 0.200/0.195 | 14 | 0.94 |  |  |  | 0.00 | does not learn |
| rank_base_c4_add:scale=3 | 0.037 | 0.94 | 0.33 | 0.13 | 1.90 | 0.154/0.165 | 7 | 0.95 |  |  |  | 0.33 | does not learn |
| rank_base_c4_add:scale=3 | 0.052 | 0.93 | 0.32 | 0.12 | 1.92 | 0.157/0.174 | 10 | 0.96 |  |  |  | 0.33 | does not learn |
| rank_base_c4_add:scale=3 | 0.1 | 0.83 | 0.34 | 0.09 | 1.91 | 0.163/0.178 | 12 | 0.92 |  |  |  | 0.32 | does not learn |
| rank_base_c4_add:scale=3 | 0.21 | 0.66 | n/a | 0.06 | 1.91 | 0.170/0.179 | 8 | 0.76 |  |  |  | 0.31 | does not learn |
| rank_base_c4_add:scale=10 | 0.037 | 0.95 | 0.35 | 0.27 | 2.81 | 0.296/0.354 | 5 | 0.94 |  |  |  | 0.25 | does not learn |
| rank_base_c4_add:scale=10 | 0.052 | 0.95 | 0.34 | 0.25 | 2.81 | 0.304/0.362 | 8 | 0.95 |  |  |  | 0.25 | does not learn |
| rank_base_c4_add:scale=10 | 0.1 | 0.89 | 0.35 | 0.20 | 2.80 | 0.325/0.366 | 12 | 0.94 |  |  |  | 0.23 | does not learn |
| rank_base_c4_add:scale=10 | 0.21 | 0.74 | n/a | 0.13 | 2.78 | 0.347/0.365 | 7 | 0.82 |  |  |  | 0.22 | does not learn |
| rank_base_c4_add:scale=30 | 0.037 | 0.92 | 0.35 | 0.35 | 3.44 | 0.382/0.474 | 5 | 0.91 |  |  |  | 0.21 | does not learn |
| rank_base_c4_add:scale=30 | 0.052 | 0.93 | 0.35 | 0.33 | 3.46 | 0.398/0.477 | 6 | 0.92 |  |  |  | 0.20 | does not learn |
| rank_base_c4_add:scale=30 | 0.1 | 0.88 | 0.34 | 0.27 | 3.48 | 0.423/0.479 | 10 | 0.91 |  |  |  | 0.18 | does not learn |
| rank_base_c4_add:scale=30 | 0.21 | 0.74 | n/a | 0.17 | 3.36 | 0.453/0.471 | 11 | 0.81 |  |  |  | 0.17 | does not learn |
| lin_base_value:eta=10,tau=1.0 | 0.037 | 0.96 | 0.43 | 0.19 | 1.52 | 0.196/0.173 | 10 | 0.96 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=1.0 | 0.052 | 0.95 | 0.43 | 0.19 | 1.53 | 0.198/0.178 | 12 | 0.96 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=1.0 | 0.1 | 0.93 | 0.50 | 0.19 | 1.62 | 0.218/0.203 | 12 | 0.96 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=10,tau=1.0 | 0.21 | 0.84 | n/a | 0.17 | 1.90 | 0.285/0.280 | 11 | 0.91 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=10,tau=3.0 | 0.037 | 0.94 | 0.49 | 0.08 | 1.21 | 0.081/0.071 | 12 | 0.98 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=3.0 | 0.052 | 0.94 | 0.49 | 0.08 | 1.21 | 0.083/0.073 | 13 | 0.97 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=3.0 | 0.1 | 0.93 | 0.60 | 0.08 | 1.24 | 0.091/0.082 | 12 | 0.97 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=3.0 | 0.21 | 0.84 | n/a | 0.07 | 1.34 | 0.120/0.114 | 11 | 0.93 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=1.0 | 0.037 | 0.94 | 0.43 | 0.35 | 2.07 | 0.348/0.336 | 6 | 0.95 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=1.0 | 0.052 | 0.93 | 0.39 | 0.34 | 2.14 | 0.351/0.348 | 5 | 0.95 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=1.0 | 0.1 | 0.91 | 0.40 | 0.32 | 2.51 | 0.379/0.398 | 6 | 0.95 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=1.0 | 0.21 | 0.83 | n/a | 0.25 | 3.36 | 0.464/0.493 | 9 | 0.88 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=3.0 | 0.037 | 0.96 | 0.43 | 0.19 | 1.52 | 0.196/0.173 | 10 | 0.96 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=3.0 | 0.052 | 0.95 | 0.43 | 0.19 | 1.53 | 0.198/0.178 | 12 | 0.96 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=3.0 | 0.1 | 0.93 | 0.50 | 0.19 | 1.62 | 0.218/0.203 | 12 | 0.96 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=3.0 | 0.21 | 0.84 | n/a | 0.17 | 1.90 | 0.285/0.280 | 11 | 0.91 |  |  |  | 0.00 | does not learn |
