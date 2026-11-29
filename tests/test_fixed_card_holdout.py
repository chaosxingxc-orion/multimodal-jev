import pytest

from tools.reports.fixed_card_holdout import SCHEMA, directional_neighbors, score


def test_direction_control_requires_opposite_gold_shared_target_and_distinct_voice():
    def row(label, word, speaker, channel='headset'):
        return dict(label=label,word=word,speaker=speaker,channel=channel,audio_sha256=word+speaker)
    candidates = {
        'up':row('louder','turn the volume up','a'),
        'down':row('quieter','turn down the volume','b'),
        'declined':row('quieter','do not turn down the volume','b'),
        'ambiguity':row('quieter','turn volume down or up','c'),
        'no_object':row('quieter','turn down','d'),
        'same_person':row('quieter','turn down the volume','a'),
        'different_mic':row('quieter','turn down the volume','b','different'),
    }
    rules = dict(seed=3,boundary_edits=[['louder','quieter','up','down']])
    result = directional_neighbors(candidates, rules, {'louder':['volume']})
    assert result['up']['id'] == 'down'
    assert result['down']['id'] == 'up'


def test_pair_metric_uses_raw_gap_and_reports_boundary_and_missing_cell():
    def pairing(a,b,cell,y,y2):
        return dict(left=a,right=b,column=0,card='light',cell=cell,member=y,partner_member=y2,
                    relation='equivalent' if y==y2 else 'boundary',proof='sealed',source_group=[a,b])
    panel = dict(schema=SCHEMA,dataset='test',labels=['light'],seal_sha256='test-seal',card_catalog_sha256='card-id',
                 official_population=4,pairs=[pairing('a','b','exact:different',1,1),
                                             pairing('c','d','boundary:different',0,1)],
                 cells={k:dict(recording_pairs=n,card_pairs=n) for k,n in
                        [('exact:different',1),('boundary:different',1),('exact:same',0)]})
    stage1=dict(a=dict(prob=[.93]),b=dict(prob=[.53]),c=dict(prob=[.8]),d=dict(prob=[.6]))
    tpo=dict(a=dict(prob=[.82]),b=dict(prob=[.81]),c=dict(prob=[.25]),d=dict(prob=[.8]))
    args=dict(dataset='test',seal='test-seal',cards='card-id',labels=['light'],published_sha='holdout')
    result = score(panel,dict(stage1=(stage1,'base'),tpo=(tpo,'end')),**args)
    same_words = result['arms']['stage1']['cells']['exact:different']
    assert same_words['p90']==pytest.approx(.4)
    assert same_words['member']['mean_probability']==pytest.approx(.73)
    assert same_words['member']['pair_brier']==pytest.approx((.07**2+.47**2)/2)
    assert same_words['nonmember'] == dict(n=0, mean_gap=None, p90_gap=None, mean_probability=None, pair_brier=None)
    assert result['arms']['stage1']['cells']['boundary:different']['directional_errors']==1
    assert result['arms']['tpo']['cells']['boundary:different']['p10']==pytest.approx(.55)
    assert result['arms']['tpo']['cells']['exact:same']['mean'] is None
    with pytest.raises(ValueError,match='scored native interface'):
        score(panel,{},**dict(args, cards='different-card'))
