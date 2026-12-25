# Simulation with known truth

False discovery rate and power of the federated, pooled and meta-analysis
approaches on 2,400 simulated datasets.

    PYTHONPATH=. python experiments/simulation/sim_fdr_power.py --outdir sim_out
    python experiments/simulation/plot_sim.py sim_out
    PYTHONPATH=. python experiments/simulation/check_vs_r.py --outdir check_out

The settings are in the dictionary `P` and in `COMPOSITIONS` at the top of
`sim_fdr_power.py`. The last command compares a few datasets with limma, edgeR
and metafor in R. Seeds are fixed, so a rerun gives the same results up to floating-point
rounding.
