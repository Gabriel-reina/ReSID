"""Verify immutable release inputs without writing or loading executable pickle."""
import argparse,hashlib,json
from pathlib import Path
from .data import DEFAULT_ROOT

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    ap.add_argument("--data",action="store_true",help="Also verify data rebuilt from MiniOneRec")
    ap.add_argument("--artifacts",action="store_true",help="Also verify downloaded checkpoints and reference artifacts")
    args=ap.parse_args();root=args.root
    manifest=json.loads((root/"MANIFEST.sha256.json").read_text());failures=[]
    files=manifest["files"]
    if args.data:files={**files,**manifest.get("external_data",{})}
    if args.artifacts:files={**files,**manifest.get("external_artifacts",{})}
    for name,expected in files.items():
        p=root/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:failures.append(name)
    print(json.dumps({"verified_files":len(files),"passed":not failures,"mismatches":failures},indent=2))
    if failures:raise SystemExit(1)
if __name__=="__main__":main()
