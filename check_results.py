"""Run without nuScenes or PyTorch: verify frozen report tables and draw the summary figure."""
from pathlib import Path
import csv,math,statistics as stats,hashlib,json
here=Path(__file__).resolve().parent
read_table=lambda x:list(csv.DictReader((here/"results_public"/x).open(encoding='utf-8-sig')))
metrics={x["group"]:x for x in read_table("metrics.csv")}
runs=read_table("per_seed.csv");curves=read_table("training.csv")
assert len(runs)==24 and len(curves)==240
for group in ['J250','J500','J','I','K','L','V','W']:
    chosen=[r for r in runs if r["group"]==group]
    assert {int(r["seed"])for r in chosen}=={42,43,44}
    for k in ['ade','fde','hit2','hit4','t1','t2','t4']:
        assert math.isclose(stats.mean(float(r[k])for r in chosen),float(metrics[group][k]),abs_tol=1e-6)
    for r in chosen:
        history=[h for h in curves if h["group"]==group and r["seed"]==h["seed"]]
        assert len(history)==10 and min(history,key=lambda h:float(h['dev_ade']))['round']==r['selected']
index=json.loads((here/'trajectory/experiment/anchor_hashes.json').read_text())
assert len(index)==len({r[2] for r in index})==1500
assert [sum(1 for r in index if r[0]=="train" and r[1]<=n) for n in [250,500,1000]]==[250,500,1000]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="424" viewBox="0 0 980 424" role="img" aria-label="Mean three-second trajectory error in meters">',
'<rect width="980" height="424" fill="#f6f9fc" rx="16"/><g fill="#183449" font-family="Arial, sans-serif">']
def text(x,y,s,fs=16,w=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{w}">{s}</text>')
text(32,40,'How does training-set size change trajectory error?',24,700)
text(32,68,'Frozen Qwen2.5-VL-3B  /  300 held-out anchors  /  three seeds  /  lower is better',16)
text(36,109,'Model',15,700);text(336,109,'ADE (m)',15,700);text(698,109,'FDE (m)',15,700)
for n,(g,label) in enumerate([('J250','250   /   one frame + history'),('J500','500   /   one frame + history'),('J','1,000   /   one frame + history'),('I','1,000   /   history only'),('K','1,000   /   three frames + history'),('L','1,000   /   three frames + history + text')]):
    y=142+n*44
    text(36,y,label,15,700 if g=='J' else 400)
    for x,k,scale in [(336,'ade',148),(698,'fde',61)]:
        v=float(metrics[g][k]);l=v*scale;color='#087968' if g=='J' else '#4578a7' if n<3 else '#7896ad'
        svg.append(f'<rect x="{x}" y="{y-14}" width="{l:.3f}" height="15" fill="{color}" rx="3"/>')
        text(x+l+9,y,f'{v:.3f}',15,600)
text(36,402,'All groups use 630 optimizer steps. Text is derived from future poses and only used as an oracle control.',14)
svg.append('</g></svg>')
(here/'results_public'/'summary.svg').write_text("\n".join(svg),encoding="utf-8")
print('OK: 24 runs, 240 validation points, 1,500 split fingerprints')
