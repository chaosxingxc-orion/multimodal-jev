"""Render both sides with the identical compiled card. Add no text/speaker fields to the model."""
import torch
from torch.nn.utils.rnn import pad_sequence
from tools.reports.card_scoring_benchmark import render


def requests(stream, uids, audio, policy):
    requests, widths = [], []
    for slot,uid in enumerate(uids):
        start=len(requests)
        requests.extend(render(audio[uid],stream.templates,stream.collate,f"{slot}:{uid}",policy))
        for pair in stream.select['anchors'].get(uid, ()):
            cards=[stream.templates[s['column']] for s in pair['supervision']]
            requests.extend(render(audio[pair['id']],cards,stream.collate,
                                   f"{slot}:{uid}:{pair['cell']}:{pair['id']}",policy))
        widths.append(len(requests)-start)
    return requests,widths


def unpack(values,widths):
    if values.shape!=(sum(widths),1): raise ValueError('incomplete fixed-card actor forward')
    return pad_sequence(values[:,0].split(widths),batch_first=True)


def expected_reference(ordinary, items):
    return pad_sequence([torch.cat((row, row.new_tensor(
        [v for q in x['select_pairs'] for v in q['reference']]))) for row,x in zip(ordinary,items,strict=True)],
        batch_first=True,padding_value=.5)
