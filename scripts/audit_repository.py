"""Read-only candidate/history audit; report rules and paths, never matched values."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

RULES = {
    'private_key': rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----',
    'github_token': rb'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}',
    'openai_style_token': rb'sk-(?:proj-)?[A-Za-z0-9_-]{30,}',
    'aws_access_id': rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b',
    'credential_url': rb'https?://[^\s/@:]+:[^\s/@]+@',
}
PATTERNS={name:re.compile(pattern) for name,pattern in RULES.items()}
SENSITIVE_PATH=re.compile(r'(^|/)(?:\.env(?:\..*)?|secrets?\.(?:toml|json)|id_rsa|id_ed25519|.*\.pem)$|(^|/)(?:logs?|\.pinakes|external|output|vault|pinakes-test)/',re.I)


def audit(root: Path, history: bool):
    def git(*args):return subprocess.check_output(['git',*args],cwd=root)
    objects=[]
    if history:
        for line in git('rev-list','--objects','--all').decode().splitlines():
            oid,_,path=line.partition(' ');objects.append((oid,path))
    else:
        # Include tracked and untracked candidate text files, excluding ignored runtime.
        for path in git('ls-files','--cached','--others','--exclude-standard','-z').decode().split('\0'):
            if path and (root/path).is_file():objects.append((None,path))
    findings=[];counts=Counter(); historical_data=[]
    if history:
        process=subprocess.Popen(['git','cat-file','--batch'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for oid,path in objects:
            if history:
                process.stdin.write((oid+'\n').encode());process.stdin.flush()
                header=process.stdout.readline().decode().strip().split()
                if len(header)!=3:raise RuntimeError('Unexpected git object response')
                _,kind,size=header;raw=process.stdout.read(int(size));process.stdout.read(1)
                if kind!='blob':continue
            else:
                raw=(root/path).read_bytes()
            counts['blobs_scanned']+=1;counts['bytes_scanned']+=len(raw)
            for name,pattern in PATTERNS.items():
                if pattern.search(raw):findings.append({'rule':name,'path':path,'object':oid})
            if SENSITIVE_PATH.search(path) and not path.endswith('.env.example'):findings.append({'rule':'sensitive_path_review','path':path,'object':oid})
            if path.startswith('evaluation/'):
                historical_data.append({'path':path,'object':oid})
    finally:
        if history:
            process.stdin.close();process.stdout.close();process.wait()
    return {'scope':'all fetched refs and reachable blobs' if history else 'candidate tracked and nonignored files',
            'method':'regex and path heuristics, not proof of absence; no matched values recorded',
            **dict(counts),'findings':findings,'historical_evaluation_blobs':historical_data,
            'refs':git('for-each-ref','--format=%(refname)').decode().splitlines() if history else []}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--history',action='store_true');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.root,a.history);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('scope','blobs_scanned','bytes_scanned')}))
    print('Rule matches:',dict(Counter(row['rule'] for row in result['findings'])))
    print('Historical evaluation blobs:',len(result['historical_evaluation_blobs']))
