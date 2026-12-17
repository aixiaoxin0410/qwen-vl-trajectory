"""Offline main metrics with raw-coordinate verification and by-log paired intervals."""
from pathlib import Path
import json,hashlib,math,sys,csv,zipfile
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def lines(p):return [json.loads(r) for r in p.read_text(encoding="utf8").splitlines() if r.strip()]
def csvout(f,data):
    with (P/f).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader();w.writerows(data)
def write(f,v):(P/f).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rotation(q):
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def norms(z):return np.linalg.norm(z,axis=-1)
def ref(rows):
    vel=np.asarray([[x["hist"][0][c]/x["hist"][0]["dt"] for c in ["x","y"]] for x in rows])
    speed=norms(vel)
    times=np.arange(1,7)/2
    omega=np.radians([x["hist"][0]["yaw"]/x["hist"][0]["dt"]for x in rows])
    angle=omega[:,None]*times
    preds={'CV':vel[:,None,:]*times[None,:,None],
           'CTRV':(speed[:,None]*times*np.sinc(angle/(2*np.pi)))[:,:,None]*np.stack((np.cos(angle/2),np.sin(angle/2)),axis=2)}
    return preds,vel,np.degrees(omega)
def scores(e):
    assert np.isfinite(e).all()
    return dict(ade=float(e.mean()),fde=float(e[...,-1].mean()),hit2=float((e[...,-1]<=2).mean()),hit4=float((e[...,-1]<=4).mean()),
        **{'t'+str(j):float(e[...,j-1].mean()) for j in range(1,7)})
def compare(rs):
    rows=[r for r in rs if r['split']=='holdout']
    b,vel,omega=ref(rows)
    true=np.array([r['gt']for r in rows])
    ds=read(P/'data/matching.json')
    assert ds['tokens']==[r['token'] for r in rows]
    log_idx={r["token"]:r["log"]for r in rows}
    assert set(ds["tokens"])==set(ds["donors"]) and all(log_idx[a]!=log_idx[z]for a,z in zip(ds["tokens"],ds["donors"]))
    cls=np.array([r['action']for r in rows])
    spd=norms(vel)
    last_speed=norms(true[:,-1]-true[:,-2])/np.array([r['actual'][-1]-r['actual'][-2]for r in rows])
    slices={t:cls==t for t in ['straight','left','right']}
    slices.update(slowing=last_speed<=spd-2,onset=(np.abs(omega)<5)&(cls!='straight'),remaining=(last_speed>spd-2))
    scenes=np.array([r['scene'] for r in rows])
    logs=np.array([r['log'] for r in rows])
    assert len(np.unique(scenes))==104 and len(np.unique(logs))==14
    runs={};errors={};per=[];frame=[];curve=[];pert=[];summary={};groups=[];init={};timing={}
    seeds=[42,43,44]
    allgroups=['I','J250','J500','J','K','L','V','W']
    for g in allgroups:
        for seed in seeds:
            folder=P/'results'/f'{g}_{seed}'
            cfg=read(folder/'config.json')
            assert cfg['split_sha256']==sha(P/'locked.jsonl')
            assert cfg["samples"]=={'J250':250,'J500':500}.get(g,1000)
            assert cfg["history"]==(g not in ("V","W")) and cfg["weak_command"]==(g=="L")
            assert cfg["frames"]==({'I':0,'K':3,'L':3,'W':3}.get(g,1))
            assert init.setdefault(seed,cfg['init'])==cfg['init']
            fin=read(folder/'finished.json');h=lines(folder/'curve.jsonl')
            assert len(h)==10 and fin['best']==min(h,key=lambda x:x['dev']['ade'])['round'] and h[-1]['updates']==630
            model=read(folder/'metrics.json')
            for x in h:curve.append(dict(group=g,seed=seed,round=x["round"],updates=x["updates"],train_loss=x["loss"],dev_ade=x["dev"]["ade"],dev_fde=x["dev"]["fde"]))
            pack=np.load(folder/'holdout.npz',allow_pickle=False)
            assert set(pack.files)==set(model)
            real=pack['original'].astype('float64');assert real.shape==(300,6,2)
            e=norms(real-true);errors.setdefault(g,[]).append(e)
            rec=dict(group=g,seed=seed,n=cfg["samples"],selected=fin['best'],dev_ade=fin['dev_ade'],seconds=fin["seconds"],peak_mib=fin["peak_mib"],**scores(e))
            per.append(rec)
            extra={}
            for what in pack.files:
                pr=pack[what].astype('float64')
                err=norms(pr-true);s=scores(err)
                assert all(abs(s[k]-model[what][k])<1e-6 for k in ['ade','fde','hit2','hit4'])
                if what=='original':continue
                extra[what]=pr.round(5).tolist()
                errors.setdefault(g+'/'+what,[]).append(err)
                pert.append(dict(group=g,seed=seed,condition=what,delta_ade=s['ade']-rec['ade'],delta_fde=s['fde']-rec['fde'],
                     delta_endpoint_m=float(norms(pr[:,-1]-real[:,-1]).mean()),**s))
            if g=='L':
                lr=norms(pack["left"][:,-1]-pack["right"][:,-1])
                rec['left_right_delta_m']=float(lr.mean())
                rec["left_minus_right_y_m"]=float((pack["left"][:,-1,1]-pack["right"][:,-1,1]).mean())
            runs[g+"_"+str(seed)]=dict(rec=rec,points=real.round(5).tolist(),variants=extra,curve=h)
            for j,r in enumerate(rows):frame.append(dict(group=g,seed=seed,index=j+1,token=r["token"],scene=r["scene"],direction=r['action'],**scores(e[j])))
    for g,pred in b.items():
        errors[g]=[norms(pred-true)]
        runs[g]=dict(points=pred.round(5).tolist())
    for g,rr in errors.items():
        x=np.stack(rr)
        s=scores(x)
        s.update(sd_ade=float(np.std(x.mean((1,2)),ddof=1) if len(rr)>1 else 0),
                 sd_fde=float(np.std(x[:,:,-1].mean(1),ddof=1) if len(rr)>1 else 0),
                 scene_ade=float(np.mean([x[:,scenes==n].mean()for n in np.unique(scenes)])),
                 scene_fde=float(np.mean([x[:,scenes==n,-1].mean()for n in np.unique(scenes)])))
        summary[g]=s
        for z,mask in slices.items():
            if mask.any():groups.append(dict(group=g,condition=z,n=int(mask.sum()),**scores(x[:,mask])))
    intervals={}
    distinct=np.unique(logs);counts=np.array([(logs==n).sum()for n in distinct])
    rng=np.random.default_rng(42);bi=rng.integers(len(distinct),size=(5000,len(distinct)))
    for a,z in [('J250','J500'),('J500','J'),('J250','J'),('I','J'),('I','K'),('J','K'),('K','L'),
                ('V','W'),('CTRV','K'),('CTRV','I'),('J','J/shuffled'),('K','K/shuffled'),('K','K/repeat_current'),
                ('K','K/reverse'),('L','L/none'),('L','L/shuffled')]:
        dev=np.array(errors[z])-np.array(errors[a])
        sample=dev.mean(axis=0)
        totals=np.array([sample[logs==n].mean(axis=1).sum() for n in distinct])
        sims=totals[bi].sum(1)/counts[bi].sum(1)
        intervals[a+" → "+z]=dict(delta_ade=float(dev.mean()),delta_fde=float(dev[:,:,-1].mean()),delta_by_seed=dev.mean((1,2)).tolist(),
            low=float(np.percentile(sims,2.5)),high=float(np.percentile(sims,97.5)),improved=int((sample.mean(1)<0).sum()))
    checked=read(P/'data/reloaded.json')
    assert len(checked)==24 and max(x['max_delta_m']for x in checked)<.05
    stats=dict(metrics=summary,deltas=intervals,sub=groups,seed=per,perturb=pert,
               checks=dict(runs=len(per),frames=len(frame),points=len(frame)*6,unique_samples=len(rows),
                  mean_speed_diff=ds['mean_speed_difference'],max_full_delta=max(x['max_delta_m'] for x in checked)),
               split=read(P/'lock_stats.json'))
    frames=[dict(i=i+1,token=r['token'],path=r["path"],scene=r["scene"],label=r["action"],gt=r["gt"],dt=r['actual'],
        speed=float(spd[i]),yaw=float(omega[i]),donor=ds['donors'][i]) for i,r in enumerate(rows)]
    csvout('metrics.csv',[dict(group=k,**v)for k,v in summary.items()]);csvout('per_seed.csv',per)
    csvout('paired.csv',[dict(pair=k,**v) for k,v in intervals.items()]);csvout("by_condition.csv",groups)
    csvout('frame_errors.csv',frame);csvout('training.csv',curve);csvout('interventions.csv',pert)
    write('stats.json',stats);write('display.json',dict(**stats,frames=frames,runs=runs))
    for g in allgroups+['CV','CTRV','J/shuffled','K/shuffled','K/repeat_current','L/none']:
        s=summary[g];print(g,*[round(s[n],4)for n in ['ade','sd_ade','fde','t1','t2','t4','hit2']])
    print("CHECKS_OK",stats['checks'])
if __name__=="__main__":
    compare(lines(P/"locked.jsonl"))
