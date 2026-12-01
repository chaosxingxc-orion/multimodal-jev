"""Frozen block assignment and complete, order-preserving reconstruction of one endpoint."""
from .evaluation_blocks import content_key


def enabled_arms(audit, rule):
    if rule != 'probability_candidates':
        raise ValueError('unknown source admission rule')
    arms = audit['results']
    base, = arms['baseline']
    names = []
    for name, rows in arms.items():
        if name == 'baseline':
            continue
        m, = rows
        if (m['accepted'], m['queries']) != (base['accepted'], base['queries']):
            raise ValueError('different source comparison population')
        if (base['errors']-m['errors'] >= audit['shared_baseline']['minimum_fewer_errors']
                and m['correct'] >= base['correct'] and m['confident_and_separated'] > base['confident_and_separated']
                and m['confident_errors'] <= base['confident_errors'] and m['hard_false'] <= base['hard_false']):
            names.append(name)
    if sorted(names) != sorted(audit[rule]):
        raise ValueError('audited admission and independent counts disagree')
    return names


def partition(ids, width, shard, total):
    if not (isinstance(width,int) and width>0 and isinstance(total,int) and 0<=shard<total):
        raise ValueError('invalid inference partition')
    return [(i, ids[i:i+width]) for i in range(shard*width,len(ids),width*total)]


def assemble(plan, arm, parts):
    count = plan['shards_per_endpoint']
    if len(parts)!=count or [p['shard'] for p in parts]!=list(range(count)):
        raise ValueError('missing or duplicate transfer partition')
    reference = content_key(plan)
    for part in parts:
        if part['plan']!=reference or part['arm']!=arm or set(part['panels'])!=set(plan['panels']):
            raise ValueError('different inference plan')
    panels={}
    for name,info in plan['panels'].items():
        binding=plan['arms'][arm]
        pid=content_key([info['reference'],binding['sha256'],binding['key']])
        records={}
        for part in parts:
            p=part['panels'][name]
            ids=[uid for _,rows in partition(info['ids'],info['block_width'],part['shard'],count) for uid in rows]
            if p['ids']!=ids or p['labels']!=info['labels'] or p['policy_id']!=pid or len(p['prob'])!=len(ids):
                raise ValueError('different inference block or checkpoint')
            records.update(zip(ids,p['prob']))
        if len(records)!=len(info['ids']):
            raise ValueError('incomplete transfer population')
        panels[name]=dict(ids=info['ids'],labels=info['labels'],policy_id=pid,prob=[records[uid] for uid in info['ids']])
    return dict(arm=arm,plan=reference,panels=panels)
