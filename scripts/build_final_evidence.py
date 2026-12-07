"""Generate reproducible plots and LaTeX tables from saved experiments."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = ('cnn', 'cnn_gru')
LEVELS = (25, 50, 75, 100)


def number(n):
    return f'{n:.2f}'


def build(development, test, output):
    output.mkdir(parents=True, exist_ok=True)
    result = json.loads((test / 'test_metrics.json').read_text())
    dev = json.loads((development / 'metrics.json').read_text())
    hist = [json.loads(row) for row in
            (development / 'history.jsonl').read_text().splitlines()]
    held = result['held_out']
    for name in (*MODELS, 'cnn_gru_shuffled'):
        assert [x['completion'] for x in held[name]] == list(LEVELS)
        assert all(x['n'] == 10 * result['test_per_class'] for x in held[name])
    fig, ax = plt.subplots(figsize=(5.1, 1.7))
    for key, label, color, marker in zip(MODELS, ('CNN', 'CNN + GRU'),
                                         ('#254F73', '#9E4525'), ('o', '^')):
        rows = [x for x in hist if x['model'] == key]
        ax.plot([x['epoch'] for x in rows], [x['mean_val_top1_pct'] for x in rows],
                color=color, label=label, linewidth=1.25, marker=marker, markersize=2.6)
    ax.set_xlabel('Epoch', fontsize=9)
    ax.set_ylabel('Mean top-1 (%)', fontsize=9)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax.tick_params(labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#dbe5ec', linewidth=.55)
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    fig.tight_layout(pad=.45)
    fig.savefig(output / 'final_learning.pdf')
    plt.close(fig)

    macros = {}
    for key, head in zip(MODELS, ('Cnn', 'Gru')):
        macros[head+'Epoch'] = str(dev['best'][key]['epoch'])
        macros[head+'Val'] = number(dev['best'][key]['mean_val_top1_pct'])
        for suffix, metric in [('One', 'top1_pct'), ('Three', 'top3_pct')]:
            macros[head+'Test'+suffix] = ' & '.join(number(x[metric]) for x in held[key])
    skips = result['screening_skips']
    invalid = skips.get('invalid', 0)
    dup = skips.get('exact_development_duplicate', 0)
    if invalid and dup:
        macros['ScreenText'] = (f'I skipped {invalid} invalid and {dup} duplicate records '
                                'before reaching that quota.')
    elif invalid:
        macros['ScreenText'] = (f'I skipped {invalid} invalid records and found no exact '
                                'matches to the development data.')
    elif dup:
        macros['ScreenText'] = (f'I skipped {dup} exact matches to the development data. '
                                'All checked records met the validity rules.')
    else:
        macros['ScreenText'] = 'All sampled drawings passed both checks.'
    out = []
    for idx, case in enumerate(result['cases']):
        label = case['name']
        for level in (25, 50, 100):
            name = f'case_{idx}_{level}.png'
            if (test / name).resolve() != (output / name).resolve():
                copyfile(test / name, output / name)
        out.append(rf'\multicolumn{{4}}{{@{{}}l}}{{\textbf{{{label.capitalize()}}}'
                   rf' (test index {case["test_index"]})}} \\[3pt]')
        out.append(r'Sketch & ' + ' & '.join(
            rf'\includegraphics[width=1.35cm]{{case_{idx}_{level}.png}}'
            for level in (25, 50, 100)) + r' \\')
        for name, title in zip(MODELS, ('CNN', 'CNN--GRU')):
            guesses = [case['views'][str(level)][name][0] for level in (25, 50, 100)]
            out.append(title + ' & ' + ' & '.join(
                rf'\textbf{{{g}}}' if g == label else g for g in guesses) + r' \\')
        if idx + 1 < len(result['cases']):
            out.append(r'\addlinespace[4pt]\midrule\addlinespace[3pt]')
    (output / 'final_cases.tex').write_text(
        r'\begin{tabular}{@{}lccc@{}}'+'\n'+r'\toprule'+'\n'
        +r'Visible points & 25\% & 50\% & 100\% \\'+'\n'+r'\midrule'+'\n'
        +'\n'.join(out)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n',
        encoding='utf-8')
    (output / 'final_results_data.tex').write_text(
        '\n'.join(rf'\newcommand{{\{k}}}{{{v}}}' for k, v in macros.items())+'\n',
        encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('development', 'test', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    build(a.development, a.test, a.output)
