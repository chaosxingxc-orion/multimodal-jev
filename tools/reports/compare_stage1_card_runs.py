"""Compare two independently audited Stage1 endpoints on the identical native card menu."""
import argparse
from functools import partial
from pathlib import Path

from multimodal_jev.context_execution import content_key, map_io
from multimodal_jev.evaluation_blocks import checked_plan, read_block
from multimodal_jev.evaluation_holdout import selected
from multimodal_jev.paired_event_decisions import compare
from tools.reports.build_transfer_holdouts import write
from tools.reports.report_card_overlay_errors import load


def observations(archive, dataset, plan_pin, policy, seal, workers):
    manifest = checked_plan(archive, load(archive / 'plan.json')['plan']['namespace'])
    plan = manifest['plan']
    source = plan['inputs'][dataset]
    if (manifest['sha256'], plan['policies']['stage1'], source['seal_sha256']) != (plan_pin, policy, seal):
        raise ValueError('archive, endpoint or population differs from the audited evaluation')
    blocks = [b for b in plan['blocks'] if (b['dataset'], b['arm']) == (dataset, 'stage1')]
    products, _ = map_io(partial(read_block, archive, manifest), blocks, workers=workers)
    rows = [r for block in products for r in block['prob']['records']]
    by_id = {r['id']: r['prob'] for r in rows}
    if len(by_id) != len(rows) or not rows:
        raise ValueError('empty or duplicated prediction population')
    return source, by_id


def paired(name, sides, seal_root, roster=None, originals=None):
    common, inputs, evidence = None, [], []
    for side in sides:
        where = Path(side['run'])
        deployment = load(where/'package/operations-local.json')['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
        entry, pins = where/'package/entry', deployment['entry_pins']
        spec = load(entry/'score.json', pins['score.json'])['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        score = load(where/'ops/score-collected.json', side['score_sha256'])
        if load(where/'ops/terminal.json') != {'exit_code': 0, 'status': 'declared_stages_finished'}:
            raise ValueError('scoring operation did not finish successfully')
        arm = score['datasets'][name]['arms']['stage1']
        policy = side['policy_id']
        plan_pin = score['replica_audit']['plan_sha256']
        port = spec['endpoints'][name]
        seal = port['cache']['seal']['sha256']
        if arm['policy_id'] != policy or score['seals'][name] != seal:
            raise ValueError('incorrect endpoint or seal')
        src, values = observations(Path(side['archive']), name, plan_pin, policy, seal, spec['io_workers'])
        mode = 'source_card_text' if port['use_source_cards'] else 'evaluation_cards'
        overlay = port[mode]
        single = spec['single_card']
        engine = port['single_card_mode']
        prompt = load(entry/'cards.json', pins['cards.json'])['config']
        proto = spec['probability_panels'][name]
        labels = list(overlay)
        signature = dict(seal=seal, roster=src.get('test_roster_sha256'), prompt=prompt,
                         encoding=single['encoding'], inference=spec['reference_inference'],
                         mode=mode, engine=engine, card_digest=content_key(overlay), labels=labels,
                         projections=single.get('combined_tile_projections') if engine=='reuse_audio_tiles' else None,
                         panel=proto)
        if common is None:
            common = signature
        if (common != signature or src[mode+'_digest'] != signature['card_digest']
                or src['use_source_cards'] != port['use_source_cards']
                or src['card_catalog_sha256'] != pins['cards.json']):
            raise ValueError('card contents, input IDs or evaluation mode differ')
        inputs.append({uid: dict(zip(labels, prob, strict=True)) for uid, prob in values.items()})
        evidence.append(dict(policy_id=policy, score_sha256=side['score_sha256'], plan_sha256=plan_pin,
                             metrics={k:v for k,v in arm.items() if k != 'confidence_bins'}))
    manifest = load(seal_root/'MANIFEST.json', common['seal'])

    def sealed(rel):
        return load(seal_root/rel, manifest['files'][rel])

    if ((roster or {}).get('sha256') != common['roster']
            or sealed('inference/'+name+'/panel.json')['candidate_ids'] != labels):
        raise ValueError('TEST roster or native candidate order differs')
    truth = selected(sealed('scoring/'+name+'/targets.json'), roster, key=lambda r:r['id'])
    result = compare(labels, truth, *inputs, interval=proto['interval'], cluster=proto['cluster'])
    for key, receipt in zip(('left', 'right'), evidence, strict=True):
        metrics = receipt['metrics']
        checks = [('top1_accuracy','top1_accuracy'), ('top1_macro_f1','top1_macro_f1'), ('brier','candidate_brier')]
        if (metrics['queries'] != len(truth) or
                any(abs(result[key][k] - metrics[m]) > 1e-12 for k,m in checks)):
            raise ValueError('paired predictions do not reproduce audited metrics')
    output = dict(comparison=result, arms=evidence, card_digest=common['card_digest'])
    if originals is not None:
        changes = []
        for original, receipt, scores in zip(originals, evidence, inputs, strict=True):
            old = load(Path(original['metrics']['path']), original['metrics']['sha256'])
            old_metrics = old['datasets'][name]['arms']['stage1']
            if old_metrics['policy_id'] != receipt['policy_id'] or old['seals'][name] != common['seal']:
                raise ValueError('historical baseline is from another endpoint or population')
            src, rows = observations(Path(original['archive']), name, original['plan_sha256'],
                                     receipt['policy_id'], common['seal'], original['workers'])
            if (any(k in src for k in ('evaluation_cards_digest','source_card_text_digest','test_roster_sha256'))
                    or len(rows) != old_metrics['queries'] or len(rows) != manifest['datasets'][name]['recordings']):
                raise ValueError('expected original full-population native baseline')
            historical = {r['id']:dict(zip(labels, rows[r['id']], strict=True)) for r in truth}
            change = compare(labels, truth, historical, scores, interval=proto['interval'], cluster=proto['cluster'])
            if (any(abs(change['right'][k]-receipt['metrics'][k]) > 1e-12 for k in ('top1_accuracy','top1_macro_f1'))
                    or (not roster and any(abs(change['left'][k]-old_metrics[k]) > 1e-12
                                         for k in ('top1_accuracy','top1_macro_f1')))):
                raise ValueError('historical comparison does not reproduce its audited population')
            changes.append(dict(comparison=change, original_plan=original['plan_sha256'],
                                original_metrics=original['metrics']['sha256']))
        output['same_endpoint_card_changes'] = changes
    return output


def run(spec):
    panels = {name: paired(name, [spec['runs'][k] for k in panel['runs']], Path(panel['seal_root']),
                           panel.get('roster'), spec.get('originals')) for name, panel in spec['panels'].items()}
    selection = panels[spec['selection']]['comparison']
    winner = spec['right'] if selection['macro_f1_delta'] >= 0 else spec['left']
    return dict(panels=panels, left=spec['left'], right=spec['right'], stage1=winner,
                selection=spec['selection'], selection_tie_policy=spec['right'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write(args.output, run(load(args.config)))
