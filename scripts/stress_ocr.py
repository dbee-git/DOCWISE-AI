"""Fresh synthetic OCR stress diagnostic; no threshold tuning, no real receipt claims."""
import argparse,random,json,time,io
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from docwise.document import parse,flatten,Word,text_words
from docwise.extraction import baseline
from docwise.linear import Linear
from docwise.neural import Neural
from docwise.evaluation import score,digest
from scripts.compare_hybrid import hybrid
from dataclasses import asdict

def edit_distance(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=nxt
    return d[-1]
def render(lines,idx,rng):
    im=Image.new('RGB',(760,640),(250,249,246));draw=ImageDraw.Draw(im)
    try:font=ImageFont.truetype('DejaVuSansMono.ttf',24 if idx%3==0 else 26)
    except OSError:font=ImageFont.load_default(size=24)
    for k,line in enumerate(lines):draw.text((40+rng.randint(-2,2),35+k*43),line,fill=(25,25,25),font=font)
    mode=idx%4
    if mode==1:im=im.rotate(1.4,resample=Image.Resampling.BICUBIC,fillcolor=(250,249,246))
    if mode==2:im=im.resize((530,446),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(.65))
    buf=io.BytesIO();im.save(buf,format='JPEG' if mode==3 else 'PNG',quality=40 if mode==3 else 90);return buf.getvalue(),'.jpg' if mode==3 else '.png'
def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=24);a=p.parse_args();rng=random.Random(92613);texts=[];ocr_rows=[];cer=[];timing=[];variants=['clean','skew 1.4 degrees','downsample + blur','JPEG quality 40'];m=Linear('models/synthetic-linear.json');n=Neural('models/synthetic-transformer');policy=json.loads(Path('reports/hybrid-experiment.json').read_text())['policy']
    import torch
    torch.set_num_threads(2)
    for i in range(a.n):
        company=f'{["Quartz","Indigo","Topaz","Amber","Jasper","Granite"][i%6]} {rng.choice(["Supplies","Trading","Outlet"])}';address=f'{rng.randrange(10,500)} {rng.choice(["Elm","Bridge","Lake","Forest"])} {rng.choice(["Road","Way","Avenue"])}';date=f'{rng.randrange(1,29):02d}/{rng.randrange(1,13):02d}/2025';total=f'{rng.randrange(20,800)}.{rng.randrange(0,100):02d}';gold=dict(company=company,address=address,date=date,total=total);item='9.25';ref=str(rng.randrange(10000,99999));layouts=[['RETAIL SALE',company,address,'Sale date '+date,'Ref '+ref,'Subtotal '+item,'Grand Total '+total,'Thank you'],[company,'Address: '+address,'Receipt no '+ref,'Date: '+date,'Items 2','Tax 3.00','TOTAL PAYABLE',total,'CARD'],['Merchant: '+company,'TAX RECEIPT',address,date,'Invoice '+ref,'Item '+item,'Amount Due '+total,'Change 0.00'],[company,'Location: '+address,'Purchased '+date,'Reference '+ref,'Total items 2','Subtotal '+item,'Balance due '+total,'Thank you']];lines=layouts[i%4];txt='\n'.join(lines);r=dict(id=f'stress-{i:03d}',group=company,entities=gold,words=[asdict(w) for w in text_words(txt)]);texts.append(r);data,ext=render(lines,i,rng);start=time.perf_counter();words=flatten(parse(data,'stress'+ext,previews=False));timing.append(round((time.perf_counter()-start)*1000,1));ocr_rows.append(r|{'words':[asdict(w) for w in words]});original=' '.join(txt.split()).casefold();observed=' '.join(w.text for w in words).casefold();cer.append(edit_distance(original,observed)/max(1,len(original)))
    engines={'rules':baseline,'linear':m.extract,'hybrid':lambda w:hybrid(w,m,policy),'neural':n.extract};result={'scope':'new synthetic receipt layouts; rendered images, not real-world accuracy; fixed engines and thresholds, no tuning','seed':92613,'documents':a.n,'variants':{x:sum(i%4==j for i in range(a.n)) for j,x in enumerate(variants)},'mean_character_error_rate':sum(cer)/len(cer),'mean_ocr_ms':sum(timing)/len(timing),'checkpoint_hashes':{'linear':digest('models/synthetic-linear.json'),'neural':digest('models/synthetic-transformer/weights.npz')},'text':{k:score(texts,v) for k,v in engines.items()},'ocr':{k:score(ocr_rows,v) for k,v in engines.items()}}
    Path('reports/ocr-stress.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:{m:round(v['micro']['f1'],4) for m,v in result[k].items()} for k in ('text','ocr')},indent=2));print('mean CER',result['mean_character_error_rate'])
if __name__=='__main__':main()
