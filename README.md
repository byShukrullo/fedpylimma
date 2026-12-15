# fedpylimma

**Federated limma-voom for privacy-preserving differential expression analysis
of bulk RNA-seq data.**

fedpylimma extends the limma-voom differential expression workflow to the
federated setting, so that multiple institutions can jointly analyse RNA-seq
data without sharing raw counts. It is built on the [Flower](https://flower.ai)
federated learning framework and exploits the additive separability of the
weighted linear-model normal equations, so that server-side aggregation
reproduces the centralized estimate exactly.


## Planned features

- Federated limma-voom (upper-quartile normalization) on the Flower framework
- Multi-group comparisons (beyond two-group designs)
- Exact equivalence between federated and centralized results

## Author

 MSc Biotechnology and Applied AI for Health,
University of Pisa.
