"""Bounded local document parsing; geometry is relative to the rendered page."""
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
import base64, re, math
import fitz
from PIL import Image, ImageOps

MAX_BYTES=10_000_000
MAX_PAGES=12
MAX_PIXELS=20_000_000
MAX_WORDS=12000
@dataclass(frozen=True)
class Word:
    text:str
    page:int
    line:int
    box:tuple[float,float,float,float]|None=None
    confidence:float|None=None
@dataclass
class Page:
    number:int
    mode:str
    words:list[Word]
    preview:str|None=None
    warning:str|None=None
    def public(self):
        return dict(number=self.number,mode=self.mode,words=[asdict(w) for w in self.words],preview=self.preview,warning=self.warning)

def text_words(text,page=1):
    return [Word(w,page,i) for i,line in enumerate(text.splitlines(),1) for w in line.split()]

def preview(im):
    im=im.copy(); im.thumbnail((1200,1600)); buf=BytesIO(); im.convert('RGB').save(buf,'JPEG',quality=85)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')

def normbox(x0,y0,x1,y1,w,h):
    return tuple(round(max(0,min(1,v)),6) for v in (x0/w,y0/h,x1/w,y1/h))

def ocr(im,n,lang='eng'):
    import pytesseract
    im=im.convert('RGB'); im.thumbnail((2600,2600))
    try:
        data=pytesseract.image_to_data(im,lang=lang,config='--psm 6',output_type=pytesseract.Output.DICT,timeout=25)
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError, RuntimeError) as e:
        raise ValueError('OCR unavailable or timed out. Install Tesseract with English language data and retry.') from e
    words=[]; lines={}
    for i,t in enumerate(data['text']):
        t=t.strip()
        if not t: continue
        key=tuple(data[k][i] for k in ('block_num','par_num','line_num'))
        ln=lines.setdefault(key,len(lines)+1)
        x,y,w,h=[int(data[k][i]) for k in ('left','top','width','height')]
        c=float(data['conf'][i]); words.append(Word(t,n,ln,normbox(x,y,x+w,y+h,*im.size),round(c/100,3) if c>=0 else None))
    return words

def parse(data:bytes,name:str,force_ocr=False,previews=True):
    if not data or len(data)>MAX_BYTES: raise ValueError('File must be nonempty and at most 10 MB.')
    ext=Path(name).suffix.lower(); pages=[]
    if ext=='.txt':
        try: text=data.decode('utf-8-sig')
        except UnicodeDecodeError as e: raise ValueError('TXT must use UTF-8.') from e
        pages=[Page(1,'text',text_words(text))]
    elif ext=='.pdf':
        try:
            doc=fitz.open(stream=data,filetype='pdf')
        except Exception as e: raise ValueError('Invalid PDF.') from e
        with doc:
            if doc.needs_pass: raise ValueError('Encrypted PDFs are not supported.')
            if not 1<=len(doc)<=MAX_PAGES: raise ValueError(f'PDF must contain 1–{MAX_PAGES} pages.')
            for i,p in enumerate(doc,1):
                # Extraction coordinates are unrotated; map to displayed page coordinates.
                width,height=p.rect.width,p.rect.height
                if not all(math.isfinite(v) and v>0 for v in (width,height)): raise ValueError('Invalid page size.')
                words=[]; lines={}
                for x0,y0,x1,y1,t,b,l,_ in p.get_text('words',sort=True):
                    r=fitz.Rect(x0,y0,x1,y1)*p.rotation_matrix
                    words.append(Word(t,i,lines.setdefault((b,l),len(lines)+1),normbox(r.x0,r.y0,r.x1,r.y1,width,height)))
                use_ocr=force_ocr or len(words)<5
                im=None
                if use_ocr or previews:
                    scale=min(3.0,2600/max(width,height)); pix=p.get_pixmap(matrix=fitz.Matrix(scale,scale),colorspace=fitz.csRGB,alpha=False)
                    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                if use_ocr: words=ocr(im,i)
                pages.append(Page(i,'ocr' if use_ocr else 'pdf-text',words,preview(im) if previews else None,
                                  None if use_ocr else 'Selectable text used; use Force OCR if the page also contains scanned content.'))
    elif ext in ('.png','.jpg','.jpeg','.tif','.tiff','.webp'):
        try:
            with Image.open(BytesIO(data)) as raw:
                if raw.width*raw.height>MAX_PIXELS: raise ValueError('Image exceeds 20 megapixels.')
                if getattr(raw,'n_frames',1)!=1: raise ValueError('Multi-frame images are not supported; use PDF.')
                im=ImageOps.exif_transpose(raw).convert('RGB'); im.thumbnail((2600,2600))
        except (OSError,Image.DecompressionBombError) as e: raise ValueError('Invalid or oversized image.') from e
        pages=[Page(1,'ocr',ocr(im,1),preview(im) if previews else None)]
    else: raise ValueError('Supported formats: PDF, PNG, JPEG, TIFF, WEBP, TXT.')
    if sum(len(p.words) for p in pages)>MAX_WORDS: raise ValueError('Document exceeds 12,000 words.')
    return pages

def flatten(pages): return [w for p in pages for w in p.words]
