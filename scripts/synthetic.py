"""Invented receipts only. Held-out merchants and layout templates by split."""
import random,json
from pathlib import Path
from dataclasses import asdict
from docwise.document import Word

def generate(split,n,seed):
    rng=random.Random(seed);rows=[]
    vendors={'train':['Aster Market','Juniper Foods','Northstar Supply','Clover Grocery','Mosaic Mart','Fern Trading','Lakeview Store','Orchid Cafe','Harbor Books','Cedar Goods'], 'validation':['Pinecrest Retail','Bluebird Cafe','Evergreen Shop'], 'test':['Coral Stationery','Maple Pantry','Silverline Market','Sunrise Outlet','Willow Hardware']}[split]
    for i in range(n):
        vendor=rng.choice(vendors); address=f'{rng.randint(11,999)} {rng.choice(["Banyan","Palm","River","Hill","Rose","Cedar","Oak"])} {rng.choice(["Road","Street","Lane"])}';date=f'{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(2021,2026)}';total=f'{rng.randint(10,950)}.{rng.randint(0,99):02d}'; tax=f'{rng.randint(1,9)}.00'; item=f'{rng.randint(2,9)}.50'; inv=str(rng.randrange(100000,999999));gold=dict(company=vendor,address=address,date=date,total=total)
        lines=[]
        def L(*parts): lines.append(parts)
        V=(vendor,'company');A=(address,'address');D=(date,'date');T=(total,'total')
        style=i%3
        if split=='train':
            if style==0:L('RECEIPT');L('Merchant:',V);L('Address:',A);L('Date:',D)
            elif style==1:L(V);L(A);L('Receipt',inv);L('Purchased',D)
            else:L('TAX INVOICE');L('Seller:',V);L(A);L(D,'Order',inv)
            L('Item Qty Price');L('Tea 1',item);L('Tax',tax);L(rng.choice(['Grand Total','Amount Due','Total','Net Total']),T);L('Paid by card');L('Thank you')
        elif split=='validation':
            if style==0:L(V);L(A);L('Purchase date',D);L('Transaction',inv)
            elif style==1:L('INVOICE');L('Company:',V);L('Location',A);L('Receipt date:',D)
            else:L(V);L('Tax receipt');L(A);L(D)
            L('Coffee',item);L('Sales tax',tax);L(rng.choice(['Total payable','Grand total','Amount due']),T);L('Visit again')
        else:
            if style==0:L('SALES RECEIPT');L(V);L(A);L('Transaction date',D);L('Ref',inv)
            elif style==1:L(V);L('RETAIL INVOICE',inv);L('Outlet',A);L('Issued on',D)
            else:L('Receipt');L('Vendor:',V);L('Shop address',A);L('Date',D)
            L('SKU Quantity Price');L('Notebook',item);L('Subtotal',item);L('Tax',tax)
            if style==0:L('Total payable');L(T)
            elif style==1:L('Balance due',T)
            else:L('Amount due',T)
            L('Cash tendered 1000.00');L('Thank you for shopping')
        # Entire missing fields occur in all splits; evaluation rewards abstention.
        missing=rng.choice([None]*12+['address','date','total'])
        words=[];tags=[];text=[]
        for ln,parts in enumerate(lines,1):
            line=[]
            for p in parts:
                value,field=p if isinstance(p,tuple) else (p,None)
                if field and field==missing:gold[field]=None;continue
                for k,t in enumerate(value.split()):
                    words.append(asdict(Word(t,1,ln)));tags.append(('B-' if k==0 else 'I-')+field if field else 'O');line.append(t)
            if line:text.append(' '.join(line))
        rows.append(dict(id=f'{split}-{i:04d}',group=vendor,words=words,tags=tags,entities=gold,text='\n'.join(text)))
    return rows

def main():
    p=Path('data/synthetic');p.mkdir(parents=True,exist_ok=True)
    for split,n,seed in [('train',360,17),('validation',90,29),('test',120,43)]:
        rows=generate(split,n,seed);(p/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows));print(split,len(rows))
if __name__=='__main__':main()
