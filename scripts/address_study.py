"""Run from repo root after pinned transcript preparation. No test-set fitting."""
from collections import Counter
from pathlib import Path
import re
import json
from sklearn.linear_model import LogisticRegression
from docwise.address import header, extract, weights
from docwise.document import Word
from docwise.evaluation import read_rows, audit_splits
from docwise.extraction import baseline, normalize
from scripts.prepare_sroie import canonical


def words(row):
    return [Word(**w) for w in row['words']]


def tokens(t):
    return Counter(re.findall(r'[^\W_]+', (t or '').casefold()))


def evaluate(rows, fn):
    hits = predicted = gold = exact = covered = 0
    for row in rows:
        value = fn(words(row))['address']['value']
        target = row['entities']['address']
        p, g = tokens(value), tokens(target)
        hits += sum((p & g).values())
        predicted += sum(p.values())
        gold += sum(g.values())
        covered += int(bool(value))
        exact += int(bool(value) and normalize('address', value) == normalize('address', target))
    return dict(n=len(rows), predicted=covered, exact=exact,
                field_f1=2*exact/max(1, covered+sum(bool(r['entities']['address']) for r in rows)),
                token_f1=2*hits/max(1, predicted+gold), token_precision=hits/max(1,predicted))


def main():
    data = {s: read_rows(Path('data/sroie')/(s+'.jsonl')) for s in ('train','validation','test')}
    audit_splits(data)
    x, y, positive = [], [], 0
    for row in data['train']:
        target = canonical(row['entities']['address'] or '')
        if not target:
            continue
        found = False
        for _, text, features in header(words(row)):
            part = canonical(text)
            if len(part) < 3:
                continue
            label = int(part in target)
            x.append(features)
            y.append(label)
            found |= bool(label)
        positive += found
    clf = LogisticRegression(fit_intercept=False, max_iter=500).fit(x,y)
    path = Path('models/address.json')
    def save(cut):
        path.write_text(json.dumps(dict(coef=clf.coef_[0].tolist(), cut=cut),indent=2)+'\n')
        weights.cache_clear()
    sweep = {}
    for cut in [-2,-1,0,1,2]:
        save(cut)
        sweep[cut] = evaluate(data['validation'], extract)
    best = max(sweep, key=lambda k: (sweep[k]['token_f1'], k))
    save(best)
    known = {r['group'] for s in ('train','validation') for r in data[s]}
    report = dict(positive_training_docs=positive, validation=sweep, cut=best)
    for name, rows in [('test',data['test']),('unseen',[r for r in data['test'] if r['group'] not in known])]:
        report[name] = {key:evaluate(rows, fn) for key,fn in [('rules',baseline),('lines',extract)]}
        report[name]['missing_reference_tokens'] = sum(
            bool(tokens(r['entities']['address']) - tokens(' '.join(w['text'] for w in r['words'])))
            for r in rows)
        print(name, report[name])
    print(positive, best, sweep[best])
    Path('reports/address.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
