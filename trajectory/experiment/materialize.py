"""Rebuild the exact selected windows from a user's nuScenes v1.0-trainval files.

This program is local only. The index contains irreversible sample-ID digests,
split membership and training stage, with no images or trajectory targets.
"""
from pathlib import Path
import hashlib,sys,json,zipfile,io,os,argparse
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from prepare_nuscenes import build_record,RuleConfig,global_pose_to_current_ego
def read(p):return json.loads(p.read_text(encoding="utf8"))
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def frame(nusc,s):
    sd=nusc.get("sample_data",s['data']['CAM_FRONT'])
    return sd,nusc.get('ego_pose',sd['ego_pose_token'])
def getrow(nusc,t,root,part,stage,maps,validate_maps=True):
    r=build_record(nusc,t,str(root),"CAM_FRONT","CAM_FRONT",RuleConfig(),maps,validate_maps)
    if not r["training_eligible"]:raise ValueError("Unexpected eligibility change. Check nuScenes and map versions.")
    s=nusc.get('sample',t);scene=nusc.get("scene",s["scene_token"]);log=scene["log_token"]
    sd,cur=frame(nusc,s);ts=sd["timestamp"];prev=[]
    for _ in range(2):
        s=nusc.get("sample",s["prev"])
        assert s['scene_token']==scene['token']
        pd,pp=frame(nusc,s);x,y,yaw=global_pose_to_current_ego(cur,pp);dt=(pd['timestamp']-ts)/1e6
        assert dt<0 and (not prev or dt<prev[-1]['dt'])
        prev.append(dict(t=s["token"],dt=dt,x=x,y=y,yaw=yaw))
    return dict(token=t,scene=scene['name'],log=log,split=part,stage=stage,origin=cur["translation"][:2],
                goal=r["future_ego_trajectory"][-1]["global_translation"][:2],lane=r["lane_relation"]["relation"],
                location=nusc.get("log",log)["location"],ts=ts,path=r["image_relpath"],
                action=r['instruction']['code'],detail=r['instruction']['detail'],hist=prev,gt=r['future_xy'],
                actual=[x['t_s'] for x in r['future_ego_trajectory']],future_tokens=[x['sample_token']for x in r['future_ego_trajectory']])
def rebuild(nusc,root,validate_maps=True):
    index=read(P/'anchor_hashes.json')
    lookup={sha(s["token"]):s["token"]for s in nusc.sample}
    maps={};rows=[]
    for part,stage,doc in index:
        rows.append(getrow(nusc,lookup[doc],root,part,stage,maps,validate_maps))
    assert len(rows)==1500
    for field in ('scene','log','token'):
        parts=[{r[field] for r in rows if r["split"]==s}for s in ['train','dev','holdout']]
        assert sum(map(len,parts))==len(set.union(*parts))
    return rows
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataroot',type=Path)
    root=parser.parse_args().dataroot.resolve()
    os.chdir(P)
    if any(Path(x).exists() for x in ['front4500.zip','locked.jsonl','cache','results']):
        raise SystemExit('Use a fresh experiment directory to prevent mixed runs.')
    from nuscenes.nuscenes import NuScenes
    db=NuScenes(version='v1.0-trainval',dataroot=str(root),verbose=False)
    rows=rebuild(db,root)
    manifest={}
    with zipfile.ZipFile('front4500.zip.part','w',zipfile.ZIP_STORED)as z:
        for r in rows:
            for t in [x['t']for x in r['hist'][::-1]]+[r['token']]:
                file=frame(db,db.get('sample',t))[0]['filename']
                assert file.startswith('samples/CAM_FRONT/') and (root/file).resolve().is_relative_to(root)
                raw=(root/file).read_bytes()
                with Image.open(io.BytesIO(raw))as image:
                    assert image.size==(1600,900) and image.format=='JPEG'
                    image.load()
                assert t not in manifest
                manifest[t]=dict(path=file,sha=hashlib.sha256(raw).hexdigest())
                z.writestr(t+'.jpg',raw)
    assert len({r['sha']for r in manifest.values()})==len(manifest)==4500
    Path('front4500.zip.part').rename("front4500.zip")
    with open('front4500.zip','rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    Path('images.sha256').write_text(digest+"  front4500.zip\n")
    Path('image_manifest.json').write_text(json.dumps(manifest),encoding='utf8')
    Path('locked.jsonl').write_bytes("".join(json.dumps(r,separators=(',',':'))+"\n" for r in rows).encode())
    Path('lock_stats.json').write_text(json.dumps(dict(sha256=hashlib.sha256(Path('locked.jsonl').read_bytes()).hexdigest())))
    for folder in ("logs","data","results","cache"):Path(folder).mkdir()
    print("1,500 windows / 4,500 front images verified")
if __name__=="__main__":main()
