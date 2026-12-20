"""Experimental receipt-header line classifier. All values retain word evidence."""
import json
import re
from pathlib import Path
from functools import lru_cache
from .extraction import line_groups, span, resolve, baseline

PATTERNS = [
    r'\b(jalan|jln|lorong|lot|taman|persiaran|jalanraya|kampung|kg|blok|tingkat|floor|road|street|avenue|lane|unit|no)\b',
    r'\b\d{5}\b', r'^\d', r'[a-z]', r'\d', r',', r'[-/]', r':',
    r'\b(tel|fax|gst|cash|tax|date|invoice|receipt|bill|phone|www|reg|time|cashier|total|counter|taxinvoice|email|qty)\b',
    r'\b(sdn|bhd|enterprise|trading|store|market|restaurant)\b',
    r'\b\d+\.\d\d\b', r'\d{7}', r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
]
PATTERNS = [re.compile(p, re.I) for p in PATTERNS]


def header(words):
    groups = [g for g in line_groups(words) if words[g[0]].page == 1][:16]
    texts = [' '.join(words[i].text for i in g) for g in groups]
    features = [[int(bool(p.search(t))) for p in PATTERNS] +
                [min(len(t), 80)/40, min(len(t.split()), 12)/6] for t in texts]
    zero = [0]*(len(PATTERNS)+2)
    padded = [zero] + features + [zero]
    for i, g in enumerate(groups):
        yield g, texts[i], [1, i/8, int(i == 0)] + sum(padded[i:i+3], [])


@lru_cache(maxsize=1)
def weights():
    return json.loads((Path(__file__).resolve().parents[1]/'models/address.json').read_text())


def extract(words):
    result = baseline(words)
    if result['address']['status'] != 'missing':
        return result
    model = weights()
    blocks = []
    previous = False
    for ids, text, x in header(words):
        positive = sum(a*b for a,b in zip(model['coef'], x, strict=True)) >= model['cut']
        if positive:
            if not previous:
                blocks.append([])
            blocks[-1].extend(ids)
        previous = positive
    candidates = [span(words, ids, 'address-lines-review') for ids in blocks
                  if len(ids) >= 2 and any(re.search('[a-z]', words[i].text, re.I) for i in ids)]
    result['address'] = resolve('address', candidates)
    return result


def suggest(words, fields):
    """Keep the existing prediction and require an explicit user choice."""
    address = fields['address']
    if address['status'] != 'missing' or address.get('alternatives'):
        return
    candidate = extract(words)['address']
    if candidate['value'] and candidate['source'] == 'address-lines-review':
        address['alternatives'] = [candidate]
