# HAOS v2 synthetic test: criteria at horizon 12

L1 lead: share of S2 replicates where route leads. L2: minimum median Spearman on wheels with spread above sigma. L3: gain over uniform as a share of the best-uniform gap (S1). L4: S0 max top-arm ratio, and mean seed TV in S1 against S0. L5: drop in k-wheel lead rate from 7 to 10 arms (pp). S4: share of replicates where route leads at the end of the reversal scenario. S3x2/S3x4: L3 gain with spreads times 2 and 4. trunc: floor-truncated share of credits in S1.

| rule | sigma | L1 | L2 | L3 | L4 S0 | TV S1/S0 | L5 | S4 | S2lo | S3x2 | S3x4 | trunc | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.037 | 0.52 | -0.03 | 0.00 | 1.59 | 0.191/0.189 | 4 | 0.54 |  |  |  | 0.00 | does not learn |
| v1 | 0.052 | 0.52 | -0.03 | 0.01 | 1.59 | 0.192/0.190 | 5 | 0.54 |  |  |  | 0.00 | does not learn |
| v1 | 0.1 | 0.55 | 0.00 | 0.01 | 1.60 | 0.200/0.192 | 5 | 0.57 |  |  |  | 0.00 | does not learn |
| v1 | 0.21 | 0.59 | n/a | 0.02 | 1.73 | 0.226/0.220 | 6 | 0.57 |  |  |  | 0.00 | does not learn |
| v1_ct | 0.037 | 0.51 | -0.03 | 0.01 | 1.25 | 0.102/0.098 | 6 | 0.54 |  |  |  | 0.00 | does not learn |
| v1_ct | 0.052 | 0.51 | -0.03 | 0.01 | 1.25 | 0.105/0.098 | 6 | 0.54 |  |  |  | 0.00 | does not learn |
| v1_ct | 0.1 | 0.56 | 0.00 | 0.02 | 1.26 | 0.125/0.104 | 5 | 0.61 |  |  |  | 0.00 | inconclusive |
| v1_ct | 0.21 | 0.64 | n/a | 0.03 | 1.56 | 0.178/0.168 | 9 | 0.63 |  |  |  | 0.00 | does not learn |
| lin_base_add:eta=10 | 0.037 | 0.82 | 0.20 | 0.04 | 1.14 | 0.092/0.070 | 15 | 0.87 |  |  |  | 0.15 | inconclusive |
| lin_base_add:eta=10 | 0.052 | 0.82 | 0.17 | 0.04 | 1.18 | 0.094/0.073 | 15 | 0.87 |  |  |  | 0.15 | inconclusive |
| lin_base_add:eta=10 | 0.1 | 0.76 | 0.22 | 0.03 | 1.26 | 0.105/0.087 | 11 | 0.84 |  |  |  | 0.16 | inconclusive |
| lin_base_add:eta=10 | 0.21 | 0.63 | n/a | 0.03 | 1.41 | 0.137/0.125 | 7 | 0.72 |  |  |  | 0.20 | inconclusive |
| lin_base_add:eta=30 | 0.037 | 0.81 | 0.20 | 0.06 | 1.33 | 0.185/0.136 | 13 | 0.87 |  |  |  | 0.24 | inconclusive |
| lin_base_add:eta=30 | 0.052 | 0.80 | 0.17 | 0.06 | 1.42 | 0.190/0.145 | 15 | 0.87 |  |  |  | 0.25 | inconclusive |
| lin_base_add:eta=30 | 0.1 | 0.73 | 0.22 | 0.06 | 1.61 | 0.210/0.176 | 12 | 0.84 |  |  |  | 0.25 | does not learn |
| lin_base_add:eta=30 | 0.21 | 0.61 | n/a | 0.04 | 1.94 | 0.264/0.244 | 10 | 0.73 |  |  |  | 0.27 | does not learn |
| lin_base_add:eta=100 | 0.037 | 0.81 | 0.15 | 0.11 | 1.76 | 0.320/0.237 | 14 | 0.87 |  |  |  | 0.27 | does not learn |
| lin_base_add:eta=100 | 0.052 | 0.79 | 0.15 | 0.10 | 1.96 | 0.327/0.258 | 14 | 0.86 |  |  |  | 0.27 | does not learn |
| lin_base_add:eta=100 | 0.1 | 0.72 | 0.21 | 0.09 | 2.34 | 0.354/0.312 | 10 | 0.84 |  |  |  | 0.28 | does not learn |
| lin_base_add:eta=100 | 0.21 | 0.60 | n/a | 0.06 | 2.83 | 0.412/0.392 | 6 | 0.73 |  |  |  | 0.28 | does not learn |
| rank_base_add:scale=10 | 0.037 | 0.91 | 0.26 | 0.07 | 1.47 | 0.146/0.138 | 16 | 0.99 |  |  |  | 0.23 | inconclusive |
| rank_base_add:scale=10 | 0.052 | 0.90 | 0.26 | 0.07 | 1.50 | 0.148/0.143 | 16 | 0.97 |  |  |  | 0.23 | inconclusive |
| rank_base_add:scale=10 | 0.1 | 0.77 | 0.22 | 0.05 | 1.50 | 0.153/0.148 | 13 | 0.89 |  |  |  | 0.24 | inconclusive |
| rank_base_add:scale=10 | 0.21 | 0.61 | n/a | 0.03 | 1.50 | 0.155/0.150 | 8 | 0.70 |  |  |  | 0.24 | inconclusive |
| rank_base_add:scale=30 | 0.037 | 0.90 | 0.22 | 0.11 | 2.07 | 0.272/0.258 | 14 | 0.99 |  |  |  | 0.27 | does not learn |
| rank_base_add:scale=30 | 0.052 | 0.87 | 0.21 | 0.10 | 2.08 | 0.276/0.268 | 15 | 0.97 |  |  |  | 0.27 | does not learn |
| rank_base_add:scale=30 | 0.1 | 0.76 | 0.21 | 0.08 | 2.09 | 0.283/0.277 | 13 | 0.89 |  |  |  | 0.28 | does not learn |
| rank_base_add:scale=30 | 0.21 | 0.61 | n/a | 0.05 | 2.10 | 0.288/0.281 | 9 | 0.70 |  |  |  | 0.29 | does not learn |
| rank_base_add:scale=100 | 0.037 | 0.87 | 0.22 | 0.15 | 2.90 | 0.400/0.395 | 15 | 0.98 |  |  |  | 0.26 | does not learn |
| rank_base_add:scale=100 | 0.052 | 0.85 | 0.22 | 0.14 | 3.04 | 0.408/0.408 | 14 | 0.96 |  |  |  | 0.26 | does not learn |
| rank_base_add:scale=100 | 0.1 | 0.74 | 0.22 | 0.11 | 3.06 | 0.424/0.423 | 11 | 0.86 |  |  |  | 0.28 | does not learn |
| rank_base_add:scale=100 | 0.21 | 0.61 | n/a | 0.06 | 3.08 | 0.432/0.429 | 7 | 0.70 |  |  |  | 0.29 | does not learn |
| std_exp:eta=0.1 | 0.037 | 1.00 | 0.37 | 0.04 | 1.13 | 0.052/0.059 | 12 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.1 | 0.052 | 1.00 | 0.31 | 0.04 | 1.13 | 0.052/0.057 | 14 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.1 | 0.1 | 0.97 | 0.34 | 0.03 | 1.13 | 0.054/0.055 | 10 | 0.98 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.1 | 0.21 | 0.81 | n/a | 0.02 | 1.13 | 0.055/0.055 | 8 | 0.84 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.037 | 1.00 | 0.37 | 0.10 | 1.38 | 0.147/0.156 | 12 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.052 | 1.00 | 0.37 | 0.10 | 1.37 | 0.150/0.153 | 14 | 1.00 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.1 | 0.96 | 0.30 | 0.08 | 1.40 | 0.155/0.155 | 12 | 0.99 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=0.3 | 0.21 | 0.81 | n/a | 0.04 | 1.42 | 0.159/0.159 | 9 | 0.85 |  |  |  | 0.00 | inconclusive |
| std_exp:eta=1.0 | 0.037 | 0.99 | 0.35 | 0.24 | 2.11 | 0.368/0.354 | 10 | 1.00 |  |  |  | 0.00 | does not learn |
| std_exp:eta=1.0 | 0.052 | 0.98 | 0.34 | 0.23 | 2.14 | 0.374/0.359 | 13 | 1.00 |  |  |  | 0.00 | does not learn |
| std_exp:eta=1.0 | 0.1 | 0.94 | 0.31 | 0.18 | 2.29 | 0.388/0.380 | 12 | 0.98 |  |  |  | 0.00 | does not learn |
| std_exp:eta=1.0 | 0.21 | 0.80 | n/a | 0.10 | 2.46 | 0.405/0.399 | 8 | 0.85 |  |  |  | 0.00 | does not learn |
| lin_base_c4_exp:expo=0.003 | 0.037 | 0.93 | 0.26 | 0.00 | 1.03 | 0.013/0.010 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.003 | 0.052 | 0.92 | 0.26 | 0.00 | 1.03 | 0.013/0.010 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.003 | 0.1 | 0.88 | 0.30 | 0.00 | 1.04 | 0.015/0.013 | 10 | 0.92 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.003 | 0.21 | 0.76 | n/a | 0.00 | 1.07 | 0.021/0.020 | 9 | 0.81 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.037 | 0.93 | 0.26 | 0.01 | 1.09 | 0.043/0.033 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.052 | 0.92 | 0.20 | 0.01 | 1.10 | 0.044/0.035 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.1 | 0.88 | 0.30 | 0.01 | 1.15 | 0.050/0.042 | 12 | 0.93 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.01 | 0.21 | 0.76 | n/a | 0.01 | 1.25 | 0.071/0.066 | 8 | 0.80 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.037 | 0.92 | 0.23 | 0.03 | 1.26 | 0.124/0.098 | 13 | 0.95 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.052 | 0.92 | 0.20 | 0.03 | 1.30 | 0.127/0.103 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.1 | 0.88 | 0.30 | 0.03 | 1.45 | 0.145/0.124 | 12 | 0.92 |  |  |  | 0.00 | inconclusive |
| lin_base_c4_exp:expo=0.03 | 0.21 | 0.76 | n/a | 0.03 | 1.79 | 0.201/0.189 | 9 | 0.80 |  |  |  | 0.00 | does not learn |
| clip_base_c4_exp:expo=0.003 | 0.037 | 0.93 | 0.26 | 0.00 | 1.03 | 0.012/0.010 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.003 | 0.052 | 0.92 | 0.23 | 0.00 | 1.03 | 0.013/0.010 | 14 | 0.94 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.003 | 0.1 | 0.87 | 0.30 | 0.00 | 1.04 | 0.014/0.012 | 11 | 0.92 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.003 | 0.21 | 0.74 | n/a | 0.00 | 1.06 | 0.017/0.017 | 8 | 0.79 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.037 | 0.93 | 0.26 | 0.01 | 1.09 | 0.042/0.033 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.052 | 0.92 | 0.20 | 0.01 | 1.10 | 0.042/0.035 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.1 | 0.87 | 0.30 | 0.01 | 1.14 | 0.046/0.041 | 12 | 0.91 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.01 | 0.21 | 0.74 | n/a | 0.01 | 1.21 | 0.058/0.056 | 7 | 0.79 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.037 | 0.92 | 0.20 | 0.03 | 1.26 | 0.122/0.098 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.052 | 0.92 | 0.20 | 0.03 | 1.30 | 0.124/0.103 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.1 | 0.87 | 0.30 | 0.03 | 1.44 | 0.137/0.121 | 12 | 0.91 |  |  |  | 0.00 | inconclusive |
| clip_base_c4_exp:expo=0.03 | 0.21 | 0.74 | n/a | 0.02 | 1.70 | 0.172/0.164 | 8 | 0.78 |  |  |  | 0.00 | inconclusive |
| rank_base_c4_add:scale=3 | 0.037 | 0.92 | 0.26 | 0.06 | 1.87 | 0.170/0.175 | 13 | 0.98 |  |  |  | 0.24 | does not learn |
| rank_base_c4_add:scale=3 | 0.052 | 0.91 | 0.21 | 0.06 | 1.88 | 0.173/0.178 | 15 | 0.96 |  |  |  | 0.24 | does not learn |
| rank_base_c4_add:scale=3 | 0.1 | 0.79 | 0.22 | 0.05 | 1.88 | 0.179/0.182 | 14 | 0.90 |  |  |  | 0.24 | does not learn |
| rank_base_c4_add:scale=3 | 0.21 | 0.64 | n/a | 0.03 | 1.87 | 0.181/0.182 | 10 | 0.72 |  |  |  | 0.24 | does not learn |
| rank_base_c4_add:scale=10 | 0.037 | 0.91 | 0.20 | 0.11 | 2.72 | 0.316/0.330 | 17 | 0.98 |  |  |  | 0.25 | does not learn |
| rank_base_c4_add:scale=10 | 0.052 | 0.90 | 0.20 | 0.10 | 2.78 | 0.320/0.337 | 16 | 0.97 |  |  |  | 0.25 | does not learn |
| rank_base_c4_add:scale=10 | 0.1 | 0.77 | 0.22 | 0.08 | 2.76 | 0.332/0.342 | 11 | 0.89 |  |  |  | 0.26 | does not learn |
| rank_base_c4_add:scale=10 | 0.21 | 0.61 | n/a | 0.04 | 2.73 | 0.341/0.342 | 9 | 0.72 |  |  |  | 0.26 | does not learn |
| rank_base_c4_add:scale=30 | 0.037 | 0.90 | 0.19 | 0.14 | 3.65 | 0.418/0.454 | 14 | 0.98 |  |  |  | 0.23 | does not learn |
| rank_base_c4_add:scale=30 | 0.052 | 0.87 | 0.19 | 0.14 | 3.65 | 0.429/0.459 | 14 | 0.97 |  |  |  | 0.23 | does not learn |
| rank_base_c4_add:scale=30 | 0.1 | 0.75 | 0.16 | 0.10 | 3.62 | 0.445/0.462 | 9 | 0.88 |  |  |  | 0.24 | does not learn |
| rank_base_c4_add:scale=30 | 0.21 | 0.61 | n/a | 0.06 | 3.59 | 0.462/0.466 | 7 | 0.71 |  |  |  | 0.25 | does not learn |
| lin_base_value:eta=10,tau=1.0 | 0.037 | 0.94 | 0.20 | 0.05 | 1.20 | 0.135/0.102 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=1.0 | 0.052 | 0.93 | 0.20 | 0.05 | 1.24 | 0.140/0.108 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=1.0 | 0.1 | 0.87 | 0.22 | 0.05 | 1.37 | 0.162/0.136 | 12 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=1.0 | 0.21 | 0.75 | n/a | 0.05 | 1.62 | 0.232/0.214 | 9 | 0.81 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=10,tau=3.0 | 0.037 | 0.93 | 0.26 | 0.02 | 1.07 | 0.050/0.037 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=3.0 | 0.052 | 0.92 | 0.20 | 0.02 | 1.08 | 0.051/0.040 | 14 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=3.0 | 0.1 | 0.88 | 0.30 | 0.02 | 1.12 | 0.059/0.049 | 11 | 0.93 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=10,tau=3.0 | 0.21 | 0.76 | n/a | 0.02 | 1.20 | 0.086/0.078 | 10 | 0.81 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=1.0 | 0.037 | 0.93 | 0.26 | 0.12 | 1.52 | 0.302/0.232 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=1.0 | 0.052 | 0.92 | 0.22 | 0.12 | 1.66 | 0.313/0.251 | 13 | 0.94 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=1.0 | 0.1 | 0.85 | 0.22 | 0.11 | 2.04 | 0.355/0.313 | 10 | 0.92 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=1.0 | 0.21 | 0.71 | n/a | 0.08 | 2.74 | 0.444/0.430 | 6 | 0.81 |  |  |  | 0.00 | does not learn |
| lin_base_value:eta=30,tau=3.0 | 0.037 | 0.94 | 0.20 | 0.05 | 1.20 | 0.135/0.102 | 13 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=3.0 | 0.052 | 0.93 | 0.20 | 0.05 | 1.24 | 0.140/0.108 | 14 | 0.95 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=3.0 | 0.1 | 0.87 | 0.22 | 0.05 | 1.37 | 0.162/0.136 | 12 | 0.94 |  |  |  | 0.00 | inconclusive |
| lin_base_value:eta=30,tau=3.0 | 0.21 | 0.75 | n/a | 0.05 | 1.62 | 0.232/0.214 | 9 | 0.81 |  |  |  | 0.00 | does not learn |
