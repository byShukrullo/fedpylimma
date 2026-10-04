#!/usr/bin/env python3
"""
Cost and scaling panel.

Feed it the text output of scaling_benchmark.py (saved with `| tee`), or a CSV
with columns nodes, samples_per_node, total_s, agg_s, comm_mb.

Usage:
  python scaling_benchmark.py --scenario A ... | tee scalingA.txt
  python scaling_benchmark.py --scenario B ... | tee scalingB.txt

  python plot_scaling_full.py --a scalingA.txt --b scalingB.txt \
      --title "TCGA-BRCA, 22,321 genes" --out scaling.png

Either --a or --b may be omitted; the figure adapts.
"""
import argparse, re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

plt.rcParams.update({"font.family":"serif","font.size":9.5,"axes.titlesize":10.5,
  "savefig.dpi":300,"savefig.bbox":"tight","axes.spines.top":False,"axes.spines.right":False})

CA, CB, CC = '#2c6fbb', '#c0392b', '#7a9a5b'

def parse(path):
    """Accept either the printed table or a CSV."""
    if path.lower().endswith('.csv'):
        d = pd.read_csv(path)
        need = {'nodes','samples_per_node','total_s','agg_s','comm_mb'}
        if not need.issubset(d.columns):
            sys.exit(f"{path}: CSV must have columns {sorted(need)}")
        return d
    rows = []
    for line in open(path):
        # e.g. "     2           621       3.31    0.0000        2.1"
        m = re.match(r'\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', line)
        if m:
            rows.append(dict(nodes=int(m.group(1)), samples_per_node=int(m.group(2)),
                             total_s=float(m.group(3)), agg_s=float(m.group(4)),
                             comm_mb=float(m.group(5))))
    if not rows:
        sys.exit(f"{path}: no result rows found. Expected lines like "
                 "'2  621  3.31  0.0000  2.1'")
    return pd.DataFrame(rows)

ap = argparse.ArgumentParser()
ap.add_argument('--a', help='Scenario A output (txt or csv)')
ap.add_argument('--b', help='Scenario B output (txt or csv)')
ap.add_argument('--title', default='')
ap.add_argument('--out', default='scaling.png')
args = ap.parse_args()
if not args.a and not args.b:
    sys.exit("give at least one of --a / --b")

A = parse(args.a) if args.a else None
B = parse(args.b) if args.b else None

ncol = 4 if (A is not None and B is not None) else 2
fig, ax = plt.subplots(1, ncol, figsize=(3.6*ncol, 3.4))
if ncol == 2: ax = np.atleast_1d(ax)
k = 0

if A is not None:
    # --- runtime + aggregation, twin axis ---
    a1 = ax[k]
    # both on the same axis, in seconds: the point is that aggregation is invisible
    a1.plot(A.nodes, A.total_s, 'o-', c=CA, ms=5, lw=1.8, label='total runtime')
    a1.plot(A.nodes, A.agg_s,   's-', c=CB, ms=5, lw=1.8, label='server aggregation')
    a1.set_xlabel('number of nodes'); a1.set_ylabel('seconds')
    a1.set_ylim(0, max(A.total_s)*1.30)
    a1.set_xticks(A.nodes)
    a1.set_title('(a) Scenario A: fixed data, more nodes', loc='left', fontweight='bold', fontsize=9.5)
    a1.legend(frameon=False, fontsize=8, loc='upper right')
    a1.annotate(f'aggregation: {A.agg_s.min()*1000:.2f} to {A.agg_s.max()*1000:.2f} ms',
                xy=(A.nodes.iloc[-1], A.agg_s.iloc[-1]), xytext=(-8, 34),
                textcoords='offset points', ha='right', fontsize=8, color=CB,
                arrowprops=dict(arrowstyle='->', color=CB, lw=.9))
    a1.text(.03, .04, f'both curves in seconds; aggregation is '
            f'{100*A.agg_s.max()/A.total_s.max():.3f}% of runtime',
            transform=a1.transAxes, fontsize=8, style='italic', color='0.35')
    k += 1

    # --- communication ---
    c = ax[k]
    c.plot(A.nodes, A.comm_mb, 'o-', c=CC, ms=5, lw=1.6)
    z = np.polyfit(A.nodes, A.comm_mb, 1)
    xs = np.linspace(min(A.nodes), max(A.nodes), 50)
    c.plot(xs, np.polyval(z, xs), ls='--', c='0.5', lw=.9, label=f'linear fit')
    c.set_xlabel('number of nodes'); c.set_ylabel('communication (MB)')
    c.set_title('(b) Communication volume', loc='left', fontweight='bold', fontsize=9.5)
    c.set_xticks(A.nodes); c.legend(frameon=False, fontsize=8)
    c.text(.04,.93, f'{A.comm_mb.min():.1f} $\\rightarrow$ {A.comm_mb.max():.1f} MB',
           transform=c.transAxes, va='top', fontsize=8,
           bbox=dict(fc='white',ec='0.8',alpha=.9,pad=3))
    k += 1

if B is not None:
    total_samples = B.nodes * B.samples_per_node
    b1 = ax[k]
    b1.plot(total_samples, B.total_s, 'o-', c=CA, ms=5, lw=1.6)
    z = np.polyfit(total_samples, B.total_s, 1)
    xs = np.linspace(total_samples.min(), total_samples.max(), 50)
    b1.plot(xs, np.polyval(z, xs), ls='--', c='0.5', lw=.9, label='linear fit')
    b1.set_xlabel('total samples'); b1.set_ylabel('total runtime (s)')
    b1.set_title('(c) Scenario B: fixed samples per node', loc='left', fontweight='bold', fontsize=9.5)
    b1.legend(frameon=False, fontsize=8)
    for x_, y_, n_ in zip(total_samples, B.total_s, B.nodes):
        b1.annotate(f'{n_}', (x_, y_), textcoords='offset points', xytext=(0,7),
                    ha='center', fontsize=7.5, color='0.35')
    b1.text(.04,.93, 'labels = number of nodes', transform=b1.transAxes, va='top',
            fontsize=7.5, style='italic', color='0.35')
    k += 1

    b2 = ax[k]
    b2.plot(B.nodes, B.agg_s*1000, 's-', c=CB, ms=5, lw=1.6, label='aggregation (ms)')
    b2.plot(B.nodes, B.comm_mb, 'o--', c=CC, ms=4, lw=1.4, label='communication (MB)')
    b2.set_xlabel('number of nodes'); b2.set_ylabel('')
    b2.set_title('(d) Scenario B: server cost', loc='left', fontweight='bold', fontsize=9.5)
    b2.set_xticks(B.nodes); b2.legend(frameon=False, fontsize=8)
    k += 1

if args.title:
    fig.suptitle(args.title, fontweight='bold', x=0.06, ha='left', y=1.04)
fig.tight_layout()
fig.savefig(args.out); fig.savefig(args.out.rsplit('.',1)[0] + '.pdf')
print(f"[saved] {args.out}")
if A is not None:
    print(f"  Scenario A: nodes {list(A.nodes)}  runtime {A.total_s.min():.2f}-{A.total_s.max():.2f}s  "
          f"agg {A.agg_s.min()*1000:.2f}-{A.agg_s.max()*1000:.2f}ms  comm {A.comm_mb.min():.1f}-{A.comm_mb.max():.1f}MB")
if B is not None:
    print(f"  Scenario B: nodes {list(B.nodes)}  runtime {B.total_s.min():.2f}-{B.total_s.max():.2f}s")
