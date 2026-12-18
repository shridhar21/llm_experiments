from pathlib import Path
import openpyxl, random, re
ROOT=Path(__file__).resolve().parent
BOOK=ROOT/'data/questionbank.xlsx'

def groups():
    wb=openpyxl.load_workbook(BOOK,read_only=True)
    out=[]
    for s in wb:
        chain=[]
        for _,n,label,q,*rest in list(s.values)[1:]:
            if not q: continue
            match=re.fullmatch(r'Follow-Up (\d+)',label)
            turn=int(match[1]) if match else 0
            if ('follow' in label.lower() and not turn) or (turn and turn!=len(chain)+1):
                raise ValueError((s.title,n,label))
            if not turn and chain: raise ValueError('Incomplete chain')
            chain.append(dict(qid=s.title.replace(' ','_')+'_'+str(n),domain=s.title,kind=label,question=q,turn=turn))
            if turn in (0,5):
                out.append(chain)
                chain=[]
        if chain: raise ValueError('Incomplete chain')
    wb.close()
    if len(out)!=128 or len({q['qid'] for g in out for q in g})!=160:
        raise ValueError('Unexpected question bank')
    return out

def schedule(mode,seed,r):
    items=groups()
    if mode=='pilot':
        items=[g for g in items if g[0]['qid'].split('_')[-1] in ('1','8','11')]
    random.Random(seed+r).shuffle(items)
    return items

if __name__=='__main__':
    print(len(groups()),'units,',sum(map(len,groups())),'questions')
