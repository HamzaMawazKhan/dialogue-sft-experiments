"""Recreate the curation post's figures from recorded evidence; no model loads."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'evidence/curation.json').read_text())
OUT = ROOT / 'figures'
ARMS = [('original-v4', 'Original targets', '#838e9f'),
        ('curated-v5', 'Curated targets', '#286658')]
BACKGROUND = '#faf9f6'


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(OUT / f'{name}.{extension}', dpi=180, facecolor=BACKGROUND)
    plt.close(fig)


def trajectory():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), facecolor=BACKGROUND)
    for arm, label, color in ARMS:
        run = DATA['training'][arm]
        train = [row for row in run['logs'] if 'loss' in row]
        validation = [row for row in run['logs'] if 'eval_loss' in row]
        steps = list(range(5, 51, 5))
        means = []
        for step in steps:
            window = [row['loss'] for row in train if step - 5 < row['step'] <= step]
            assert len(window) == 5
            means.append(sum(window) / len(window))
        axes[0].plot(steps, means, 'o-', color=color, label=label, lw=2)
        x = [0] + [row['step'] for row in validation]
        y = [run['initial_validation_loss']] + [row['eval_loss'] for row in validation]
        axes[1].plot(x, y, 'o-', color=color, lw=2)
        best = min(range(len(y)), key=y.__getitem__)
        axes[1].scatter(x[best], y[best], marker='*', s=190, color=color,
                        edgecolor='white', zorder=5)
        screening = sorted(DATA['screen'][arm], key=lambda row: row['step'])
        axes[2].plot([row['step'] for row in screening],
                     [row['clear_error'] for row in screening], 'o-', color=color, lw=2)
    titles = ['Training loss', 'Common development loss', 'Speaker errors during screening']
    labels = ['Cross-entropy · five-update mean', 'Cross-entropy · same 20 examples',
              'Summaries with errors / 25']
    for ax, title, label in zip(axes, titles, labels):
        ax.set_facecolor(BACKGROUND)
        ax.set_title(title, loc='left', fontweight='bold', pad=15)
        ax.set(xlabel='Training updates', ylabel=label, xticks=[0, 10, 20, 30, 40, 50])
        ax.grid(alpha=.16)
    axes[2].set_ylim(0, 25)
    axes[0].legend(frameon=False, fontsize=10)
    fig.suptitle('How the experiment unfolded', x=.06, y=.99, ha='left', fontsize=19, fontweight='bold')
    fig.text(.06, .055, 'Training targets differ, so compare training trends—not absolute losses between arms. Stars mark minimum development loss.', fontsize=10, color='#555d63')
    fig.text(.06, .015, 'Development loss uses original-style references. Screening uses 25 conversations; the final comparison uses 100.', fontsize=10, color='#555d63')
    fig.subplots_adjust(left=.06, right=.98, top=.8, bottom=.24, wspace=.31)
    save(fig, 'experiment-trajectory')


def comparison():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), facecolor=BACKGROUND)
    for ax, metric, title in zip(axes, ['coverage', 'clear_error'],
        ['Key-fact coverage · higher is better', 'Summaries with speaker errors · lower is better']):
        values = [DATA['validation'][arm][metric] * (100 if metric == 'coverage' else 1)
                  for arm, _, _ in ARMS]
        bars = ax.bar([a[1] for a in ARMS], values, color=[a[2] for a in ARMS], width=.54, zorder=3)
        ax.set_facecolor(BACKGROUND)
        ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
        ax.grid(axis='y', color='#e5e4df', zorder=0)
        ax.set_title(title, loc='left', fontsize=12, pad=20)
        for bar, value in zip(bars, values):
            label = f'{value:.1f}%' if metric == 'coverage' else f'{int(value)} / 100'
            ax.text(bar.get_x() + bar.get_width()/2, value+2, label, ha='center', fontweight='bold', fontsize=15)
    fig.suptitle('More information. More speaker mistakes.', x=.07, ha='left', fontsize=20, fontweight='bold', y=.98)
    fig.text(.07, .07, 'Same 100 validation conversations · Qwen2.5-1.5B · same 200 training conversations', fontsize=10, color='#555d63')
    fig.text(.07, .025, 'Selected checkpoints: original step 25; curated step 15. Validation results—not fresh-test results.', fontsize=10, color='#555d63')
    fig.subplots_adjust(left=.07, right=.98, top=.80, bottom=.22, wspace=.24)
    save(fig, 'curation-comparison')


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    trajectory()
    comparison()
    print(f'Wrote figures to {OUT}')
