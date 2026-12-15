"""Exploratory follow-up after initial test inspection. Policy selected from validation only.
This is NOT a new independent test; use a fresh real-data holdout before deployment.
"""
import json
from pathlib import Path
from docwise.evaluation import read_rows,score
from docwise.extraction import baseline,FIELDS
from docwise.linear import Linear

def hybrid(words,model,policy):
    rules=baseline(words);learned=model.extract(words)
    return {f:(learned[f] if policy[f]=='linear' else rules[f]) for f in FIELDS}
def main():
    m=Linear('models/synthetic-linear.json');val=read_rows('data/synthetic/validation.jsonl');test=read_rows('data/synthetic/test.jsonl');a=score(val,baseline);b=score(val,m.extract)
    policy={f:'linear' if b['per_field'][f]['f1']>a['per_field'][f]['f1'] else 'rules' for f in FIELDS};out=dict(scope='exploratory synthetic follow-up after initial test inspection; not independent',policy=policy,validation_field_f1={f:{'rules':a['per_field'][f]['f1'],'linear':b['per_field'][f]['f1']} for f in FIELDS},test=score(test,lambda w:hybrid(w,m,policy)))
    Path('reports/hybrid-experiment.json').write_text(json.dumps(out,indent=2));print(policy,out['test']['micro'],out['test']['all_fields_exact'])
if __name__=='__main__':main()
