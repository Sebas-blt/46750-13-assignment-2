"""Regenerate Q3 report plots from archived solutions and test CSV files."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    root = Path('results/q3')
    output = root / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    names = ['deterministic', 'neutral_n3', 'neutral_n5', 'cvar_n5_l10_restricted']
    labels = ['DP', 'SDP N=3', 'SDP N=5', 'Restricted CVaR']
    data = [pd.read_csv(root / f'{n}_oos.csv') for n in names]
    summaries = [pd.read_csv(root / f'{n}_summary.csv').iloc[0] for n in names]

    def prices(path):
        values = {}
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith('x['):
                values[int(parts[0][2:-1])] = float(parts[1])
        return [values[h] for h in range(24)]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / name, dpi=300, bbox_inches='tight')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    profiles = [prices('q3_debug_BB_IR_I.sol'),
                pd.read_csv(root / 'neutral_n3_prices.csv')['price'],
                prices('q3_solution_5scenarios_BB_IR_I.sol')]
    for label, p in zip(labels, profiles):
        ax.step(range(25), list(p) + [p[-1] if isinstance(p, list) else p.iloc[-1]], where='post', label=label)
    ax.set(xlabel='Hour', ylabel='Internal price (DKK/kWh)', xlim=(0, 24), xticks=range(0, 25, 2))
    ax.legend(frameon=False)
    save(fig, 'q3_01_prices.png')

    for col, ylabel, filename in [('welfare_cost', 'Welfare cost (DKK)', 'q3_02_welfare_distribution.png'),
                                  ('budget', 'Manager budget (DKK)', 'q3_03_budget_distribution.png')]:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.boxplot([d[col] for d in data], tick_labels=labels, showmeans=True)
        ax.set_ylabel(ylabel)
        if col == 'budget':
            ax.axhline(0, linestyle='--', label='Budget balance')
            ax.legend(frameon=False)
        save(fig, filename)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = list(range(len(names)))
    ax.bar([i-.18 for i in x], [s['IR_violation_frequency'] for s in summaries], .36, label='Individual')
    ax.bar([i+.18 for i in x], [s['joint_IR_violation_frequency'] for s in summaries], .36, label='At least one consumer')
    ax.set(xticks=x, xticklabels=labels, ylabel='Violation frequency (%)', ylim=(0, 100))
    ax.legend(frameon=False)
    save(fig, 'q3_04_individual_rationality.png')


if __name__ == '__main__':
    main()
