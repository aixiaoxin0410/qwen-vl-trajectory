"""Check saved artifacts and split transfer of raw metrics from model parameters."""
import json,hashlib,zipfile,os,shutil
from pathlib import Path
P=Path(__file__).resolve().parent
os.chdir(P)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def pack(tag,files):
    table={}
    dest=P/(tag+".zip")
    with zipfile.ZipFile(dest.with_suffix(".partial"),"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(files):
            if not f.is_file():continue
            assert not f.is_symlink() and f.resolve().is_relative_to(P) and f.stat().st_size<50000000,f
            n=f.relative_to(P).as_posix()
            table[n]=sha(f);z.write(f,n)
        z.writestr(tag+'_manifest.json',json.dumps(table,indent=1))
    dest.with_suffix(".partial").replace(dest)
    checksum=sha(dest)
    dest.with_suffix('.sha256').write_text(checksum+"  "+dest.name+"\n")
    print("ARCHIVE_OK",tag,len(table),dest.stat().st_size,checksum,flush=True)
assert "EVAL_OK" in Path("logs/evaluate.log").read_text()
assert "TRAIN_OK" in Path("logs/train.log").read_text()
assert len(read("data/reloaded.json"))==24
weights=[]
for group in ['J250','J500','J','I','K','L','V','W']:
    for s in [42,43,44]:
        r=P/'results'/f"{group}_{s}"
        assert sha(r/'best.pt')==read(r/'finished.json')['weights_sha256']
        assert read(r/'metrics.json')['original']['ade']>0
        weights.append(r/'best.pt')
src={p.name:sha(p) for p in [*P.glob('*.py'),*P.glob('*.sh')]}
for file in ["trajectory_model.py","prepare_nuscenes.py"]:
    src["../"+file]=sha(P.parent/file)
Path('data/code_sha256.json').write_text(json.dumps(src,indent=2))
files=[P/'locked.jsonl',P/'lock_stats.json',P/'image_manifest.json',P/'images.sha256']
for name in ['data','logs','results']:
    files.extend(f for f in (P/name).rglob("*") if f.is_file() and f.suffix in ('.log','.csv','.npz','.jsonl','.json','.txt'))
pack("analysis",files)
pack("heads",weights)
print("COMPLETE")
