import glob
import json
import matplotlib.pyplot as plt

SPLIT = 'test'
# Métodos de la curva: el mejor de cada familia según Recall@10 en validación
CURVE = {
    'tf-idf': 'TF-IDF',
    'bm25_k11.2_b0.75': 'BM25',
    'dpr_own_mean': 'DPR from scratch (mean)',
    'dpr_bert_mean': 'DPR BERT (mean)',
}
COLUMNS = ['P@1', 'P@10', 'R@10', 'R@100', 'Hit@10', 'MRR@10', 'nDCG@10']

results = []
for path in glob.glob('results/*.json'):
    with open(path) as f:
        result = json.load(f)
    if result.get('split') == SPLIT:
        results.append(result)
results.sort(key=lambda r: (r['dataset'], r['method']))
print(f'{len(results)} results')

# files de la taula de latex
tex_rows = []
for r in results:
    values = ' & '.join(f"{r['metrics'][c]:.3f}" for c in COLUMNS)
    method = r['method'].replace('_', '\\_')
    tex_rows.append(f"{r['dataset']} & {method} & {values} \\\\")
with open(f'results/table_{SPLIT}.tex', 'w') as f:
    f.write('\n'.join(tex_rows))

# taula en markdown
md_rows = [
    '| Dataset | Method | ' + ' | '.join(COLUMNS) + ' | ms/query |',
    '|' + '---|' * (len(COLUMNS) + 3),
]
for r in results:
    ms_per_query = 1000 * r['search_time'] / r['metrics']['num_queries']
    values = ' | '.join(f"{r['metrics'][c]:.3f}" for c in COLUMNS)
    md_rows.append(f"| {r['dataset']} | {r['method']} | {values} | {ms_per_query:.1f} |")
markdown = '\n'.join(md_rows)
print(markdown)
with open(f'results/table_{SPLIT}.md', 'w') as f:
    f.write(markdown)

# curva de recall
for dataset in sorted({r['dataset'] for r in results}):
    plt.figure(figsize=(5, 3.5))
    for r in results:
        if r['dataset'] != dataset or r['method'] not in CURVE:
            continue
        ks = sorted(int(key[2:]) for key in r['metrics'] if key.startswith('R@'))
        plt.plot(ks, [r['metrics'][f'R@{k}'] for k in ks], marker='o', label=CURVE[r['method']])
    plt.xscale('log')
    plt.xlabel('k')
    plt.ylabel('Recall@k')
    plt.title(f'{dataset} ({SPLIT})')
    plt.legend(fontsize=7)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/recall_vs_k_{dataset}_{SPLIT}.png', dpi=200)
    plt.close()
