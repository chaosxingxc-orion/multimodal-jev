"""Freeze a frozen-reference-conditioned, source-component-disjoint fit/probe panel."""
import argparse
import json
from pathlib import Path
import torch

from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read, tag, annotations, components


def build(c, design):
    pool=Path(c['pool']);m=read(checked(pool/'MANIFEST.json',c['pool_sha256']))
    rows=read(checked(pool/'rows.json',m['files']['rows.json']))
    ann=annotations(c['annotations'],set(rows))
    roots=components(rows,ann)
    src=Path(c['output']);r=read(src/'summary.json')
    pairs=[v for line in checked(src/'source-pairs.jsonl',r['source_pairs_sha256']).read_text().splitlines()
           if (v:=json.loads(line))['mutual_negative'] and v['rank']>=design['rank_min']]
    pairs.sort(key=lambda v:tag(f"{design['seed']}:{v['anchor']}"))
    used=set(); records=[];ref=torch.load(checked(pool/'reference.pt',m['files']['reference.pt']),weights_only=True)
    # Draw equally many disjoint reciprocal examples. Fit and holdout see no
    # source component in common; distinct audio is not sufficient.
    n=design['examples_per_partition']
    for v in pairs:
        u,b=v['anchor'],v['mutual_negative'];g,j=rows[u]['gold'],rows[b]['gold']
        if {roots[u],roots[b]}&used:continue
        phase=design['partitions'][len(records)%len(design['partitions'])]
        vals=ref[[rows[u]['index'],rows[b]['index']]][:,[g,j]]
        records.append(dict(ids=[u,b],cards=[g,j],phase=phase,ref=vals.tolist()))
        used.update([roots[u],roots[b]])
        if len(records)==n*len(design['partitions']):break
    if len(records)!=n*len(design['partitions']) or len(used)!=2*len(records):raise ValueError('insufficient independent pairs')
    ids=[u for v in records for u in v['ids']]
    return dict(pool_manifest=c['pool_sha256'],roster_sha=r['source_pairs_sha256'],examples=records,
                protocol=design,rows={u:{k:rows[u][k] for k in ('audio_sha256','group')} for u in ids})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('config');ap.add_argument('local');ap.add_argument('design',type=Path)
    a=ap.parse_args();c,_=load_config(a.config,a.local)
    print(json.dumps(build(c,read(a.design)),indent=2))
