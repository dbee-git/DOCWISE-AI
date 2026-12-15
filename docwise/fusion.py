"""Conservative evidence-preserving fusion; no cross-engine score comparison."""
from .extraction import FIELDS, normalize


def combine(rules, learned):
    """Agreement uses learned evidence; missing fields can use the other engine.
    Conflicts (including ambiguous candidates) require human selection. The
    original heuristic rank and uncalibrated model score are never compared.
    """
    out = {}
    for f in FIELDS:
        a, b = rules[f], learned[f]
        def candidates(x):
            return ([x] if x['value'] is not None else []) + x.get('alternatives', [])
        def unique(rows, exclude=None):
            seen = {normalize(f, exclude)}; vals = []
            for row in rows:
                key = normalize(f, row['value'])
                if key not in seen and row.get('evidence'):
                    seen.add(key); vals.append({k:v for k,v in row.items() if k != 'alternatives'})
            return vals
        av,bv=a['value'],b['value']
        both=av is not None and bv is not None
        conflict=(both and normalize(f,av)!=normalize(f,bv)) or a['status']=='ambiguous' or b['status']=='ambiguous'
        if conflict:
            out[f]=dict(value=None,status='ambiguous',source='fusion-disagreement',score=None,evidence=[],alternatives=unique(candidates(a)+candidates(b)),fusion='disagreement')
        elif both:
            out[f]={**b,'alternatives':unique(candidates(a)+candidates(b),bv),'fusion':'agreement'}
        elif av is not None or bv is not None:
            picked=a if av is not None else b
            out[f]={**picked,'alternatives':unique(candidates(picked),picked['value']),'fusion':'rules fallback' if av is not None else 'transformer only'}
        else:
            out[f]={**a,'fusion':'missing'}
    return out
