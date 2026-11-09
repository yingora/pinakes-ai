"""Run only the bundled fictional Vault; all generated state uses --runtime."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from pinakes.application import PinakesApplication
from pinakes.config import ApplicationConfig
from pinakes.graph import load_graph
from pinakes.indexing import load_chunks


def run(runtime: Path):
    vault = Path(__file__).resolve().parents[1] / 'deployment/demo-vault'
    app = PinakesApplication(ApplicationConfig(vault_path=vault, vault_kind='demo', runtime_root=runtime))
    started=time.perf_counter()
    status=app.rebuild_index()
    if not status.ready:raise RuntimeError(status.detail)
    chunks=load_chunks(app.config.chunks_path)
    for chunk in chunks:
        raw=(vault/chunk.source_path).read_text(encoding='utf-8').splitlines()
        for offset,line in enumerate(chunk.text.splitlines()):
            if line not in raw[chunk.start_line-1+offset]:
                raise AssertionError('Source span drift')
        if 'status: fictional-demo-only' in chunk.text:raise AssertionError('Metadata entered evidence')
    answers=[]
    for question in ['Who owns the Aurora project?', 'What is the Aurora camera serial number?']:
        before=time.perf_counter();result=app.ask(question)
        answers.append({'question':question,'answer':result.answer,'seconds':time.perf_counter()-before,
                        'status':result.grounding_status.value,'citations':[asdict(c) for c in result.citations],
                        'unknown_labels':list(result.unknown_citation_labels)})
    return {'scope':'fictional smoke, not a quality benchmark','index_schema':'3','model':app.config.ollama_model,
            'chunks':len(chunks),'source_spans_checked':True,'answers':answers,'total_seconds':time.perf_counter()-started}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--runtime',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.runtime.exists():raise SystemExit('Choose a fresh isolated runtime directory')
    result=run(args.runtime)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
