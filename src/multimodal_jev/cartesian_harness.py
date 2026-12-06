"""Episode-local rule × recording decisions; all IDs belong to eligible source TRAIN."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .harness_topk import DUAL_TERMS, validate_dual

MODE = 'global_actor_cartesian'
TERMS = (*DUAL_TERMS, 'variance', 'contrast')


PARTIAL = 'positive_set_pl'
EXPECTED = 'expected_partial_order_pl'


def partial_episode(cfg):
    return cfg.get('training_credit') in (PARTIAL, EXPECTED)


def active_terms(cfg):
    if cfg.get('training_credit') == EXPECTED:
        terms = ('contrast','positive_consistency','set_nll','expected_reward_loss')
        terms = (*terms, 'select_bce') if 'select_role_weights' in cfg else terms
        if cfg.get('margin_mode') == 'all_pairs_log_hinge':
            terms = (*terms, 'all_pairs_margin')
        return (*terms, 'paired_template') if 'paired_template' in cfg else terms
    if partial_episode(cfg):
        return ('contrast', 'positive_consistency', 'partial_order')
    if cfg.get('training_credit') == 'rank_consistency':
        return tuple(k for k in TERMS if k != 'selection')
    return TERMS


def effective_weights(cfg):
    """Fixed positive multiplier on business credit, with raw terms left auditable."""
    if 'expected_reward_scale' in cfg:
        factor = cfg['expected_reward_scale']
        if (cfg.get('training_credit') != EXPECTED or type(factor) not in (float,int)
                or not math.isfinite(factor) or factor <= 0 or 'business_loss_scale' in cfg):
            raise ValueError('invalid expected reward scale')
        w = {k: v*(factor if k == 'expected_reward_loss' else 1.) for k,v in cfg['weights'].items()}
        total = sum(w.values())
        return {k:v/total for k,v in w.items()}
    scale = cfg.get('business_loss_scale', 1.)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('invalid fixed business loss scale')
    if 'business_loss_scale' in cfg and cfg.get('training_credit') != 'rank_consistency':
        raise ValueError('business scaling requires threshold-free credit')
    return {k: v * scale if k in ('ranking', 'variance') else v for k,v in cfg['weights'].items()}


def validate(cfg, classes):
    effective_weights(cfg)
    if 'margin_mode' in cfg and (cfg['margin_mode'] != 'all_pairs_log_hinge'
            or cfg.get('contrast_space') != 'raw_logits' or cfg.get('training_credit') != EXPECTED
            or 'probability_deficit_logit_scale' in cfg):
        raise ValueError('all-pairs margin requires plain raw-logit InfoNCE and the expected order objective')
    omitted = cfg.get('omitted_template_credit', 0.)
    if 'omitted_template_credit' in cfg and (not 0 < omitted < 1 or 'paired_template' in cfg
            or cfg.get('margin_mode') != 'all_pairs_log_hinge' or 'expected_reward_scale' in cfg):
        raise ValueError('invalid template ablation')
    if 'paired_template' in cfg:
        c = cfg['paired_template']
        if (cfg.get('training_credit') != EXPECTED or 'select_role_weights' not in cfg
                or cfg.get('contrast_space') != 'raw_logits' or 'expected_reward_scale' in cfg
                or ('margin_mode' not in cfg and not 0 < cfg.get('probability_deficit_logit_scale', 0) < math.inf)
                or c.get('confusion_mode','single') not in ('single','joint_top_k')
                or (c.get('confusion_mode') == 'joint_top_k' and cfg.get('margin_mode') != 'all_pairs_log_hinge')
                or not 0 < c['strict_slack'] < c['margin'] < 1 or c['margin'] != cfg['margin']
                or not 0 < c['protection_inner'] < c['protection_outer'] < 1
                or not 0 <= c['neutral_radius'] < 1 or type(c['few_shot_count']) != int
                or c['few_shot_count'] < 0 or len(c['weights'])!=3
                or not all(0 < x < 1 for x in c['weights']) or not math.isclose(sum(c['weights']),1)):
            raise ValueError('invalid joint template objective')
    if 'select_role_weights' in cfg:
        roles = cfg['select_role_weights']
        if (cfg.get('training_credit') != EXPECTED or not isinstance(roles, dict)
                or set(roles) != {'positive','wrong_card','wrong_audio'}
                or not all(type(v) in (float,int) and math.isfinite(v) and v > 0 for v in roles.values())
                or not math.isclose(sum(roles.values()), 1)):
            raise ValueError('invalid Select BCE role weights')
    alpha = cfg.get('complete_reward_share')
    if cfg.get('training_credit') == EXPECTED:
        if type(alpha) not in (int,float) or not 0 < alpha < 1:
            raise ValueError('complete_reward_share must be between zero and one')
    elif 'complete_reward_share' in cfg:
        raise ValueError('reward share requires expected reward objective')
    if 'training_credit' in cfg:
        w = cfg['weights']
        if (cfg['training_credit'] not in ('rank_consistency', PARTIAL, EXPECTED) or cfg['mode'] != MODE
                or cfg['anchor_population'] != 'all_eligible_support'
                or any(k in cfg for k in ('selection_credit','initial_threshold','ema_beta','gate_temperature'))
                or type(cfg['sampling_seed']) is not int or cfg['sampling_seed'] < 0
                or any(type(cfg.get(k)) is not int or cfg[k] < 1 for k in
                       ('anchor_only_recordings_per_label','scan_row_cap','gradient_row_cap','forward_row_cap','top_k'))
                or cfg['classes'] != classes or cfg['top_k'] >= classes or not 0 < cfg['margin'] < 1
                or set(w) != set(active_terms(cfg)) or not math.isclose(sum(w.values())+omitted,1.)
                or not all(math.isfinite(x) and x > 0 for x in (*w.values(),cfg['rank_temperature'],cfg['contrast_temperature']))):
            raise ValueError('invalid threshold-free Cartesian objective')
        if partial_episode(cfg) and cfg['anchor_only_recordings_per_label'] != 4:
            raise ValueError('exact top-set candidate supports four positives')
        return
    if (cfg['mode'] != MODE or cfg['selection_credit'] != 'two_sided_log'
            or cfg['anchor_population'] != 'all_eligible_support'
            or not math.isfinite(cfg['contrast_temperature']) or cfg['contrast_temperature'] <= 0
            or type(cfg['sampling_seed']) != int or cfg['sampling_seed'] < 0
            or set(cfg['weights']) != set(TERMS) or any(not math.isfinite(v) or v <= 0 for v in cfg['weights'].values())
            or not math.isclose(sum(cfg['weights'].values()),1.)):
        raise ValueError('invalid Cartesian harness settings')
    if 'anchor_only_recordings_per_label' in cfg and (
            type(cfg['anchor_only_recordings_per_label']) != int or cfg['anchor_only_recordings_per_label'] < 1):
        raise ValueError('positive number of recordings per label required')
    w = cfg['weights']
    validate_dual(dict(cfg, weights={k:w[k]/sum(w[j] for j in DUAL_TERMS) for k in DUAL_TERMS}), classes)


class EpisodePlan:
    """Draw before bucketing; bound lengths for every possible actor nomination."""
    def __init__(self, gold, frames, classes, seed, epoch):
        rng = np.random.default_rng([seed, epoch])
        self.rival = np.empty((len(gold), classes), np.int32)
        self.max_frames = np.array(frames, copy=True)
        for c in range(classes):
            ids = np.flatnonzero(gold == c)
            if not len(ids):
                raise ValueError('empty eligible source class')
            self.rival[:,c] = draws = rng.choice(ids, size=len(gold))
            self.max_frames = np.maximum(self.max_frames, np.where(gold == c, 0, frames[draws]))

    def matrix(self, ids, gold, rivals):
        cards = np.column_stack((gold[ids], rivals))
        rows = np.column_stack((ids, self.rival[np.asarray(ids)[:,None], rivals]))
        return rows, cards


class AnchorEpisodePlan:
    """Uniform distinct recordings per class; own-class sample starts with the anchor."""
    def __init__(self, gold, frames, classes, seed, epoch, m):
        self.m = m
        rng = np.random.default_rng([seed,epoch])
        self.draws = np.empty((len(gold),classes,m),np.int32)
        self.max_frames = frames.copy()
        for c in range(classes):
            pool = np.flatnonzero(gold==c)
            if len(pool)<m:
                raise ValueError('insufficient distinct recordings in eligible class')
            draw = self.draws[:,c]
            # Vectorised partial sampling without replacement; m is small.
            for j in range(m):
                idx = rng.integers(len(pool)-j,size=len(gold))
                for used in np.sort(draw[:,:j],axis=1).T:
                    idx += idx >= used
                draw[:,j] = idx
            # Condition the own-class sample on including the anchor at position zero.
            # Swapping the first choice with the anchor index is a uniform relabeling
            # of the remaining sample conditional on the original first choice.
            own = draw[pool].copy()
            own_index = np.arange(len(pool))
            own[:,1:] = np.where(own[:,1:]==own_index[:,None],own[:,:1],own[:,1:])
            own[:,0] = own_index
            draw[pool] = own
            draw[:] = pool[draw]
            self.max_frames = np.maximum(self.max_frames,frames[draw].max(1))

    def matrix(self, ids, gold, rivals):
        cards = np.column_stack((gold[ids],rivals))
        rows = self.draws[np.asarray(ids)[:,None],cards]
        return rows.reshape(len(ids),cards.shape[1]*self.m),cards


def episode_plan(gold, frames, classes, cfg, epoch):
    args = (gold,frames,classes,cfg['sampling_seed'],epoch)
    if 'anchor_only_recordings_per_label' in cfg:
        return AnchorEpisodePlan(*args,cfg['anchor_only_recordings_per_label'])
    return EpisodePlan(*args)


def kept_coordinates(card_count, m):
    # First m true-A pairs, then the k wrong cards for each of the (k+1)*m recordings.
    owner = np.repeat(np.arange(card_count),m)
    r,c = np.nonzero(owner[:,None] != np.arange(card_count))
    return np.r_[np.arange(m),r],np.r_[np.zeros(m,dtype=int),c]


def grid_logits(scorer, tiles, ids, gold, rivals, plan, cfg):
    rows, cards = plan.matrix(ids, gold, rivals)
    if 'anchor_only_recordings_per_label' in cfg:
        m = cfg['anchor_only_recordings_per_label']
        if partial_episode(cfg):
            k = cfg['top_k']
            # Class draws use the sealed length plan. Skip the last rival recording
            # per rival class and every cell outside the two anchor axes.
            rival_rows = np.arange(m,(k+1)*m).reshape(k,m)[:,:m-1].ravel()
            r = np.r_[np.arange(m),np.zeros(k,int),rival_rows]
            c = np.r_[np.zeros(m,int),np.arange(1,k+1),np.zeros(len(rival_rows),int)]
        else:
            r,c = kept_coordinates(cards.shape[1],m)
        keys = rows[:,r]*len(tiles) + cards[:,c]
    else:
        keys = rows[:,:,None]*len(tiles) + cards[:,None,:]
    # Filter before scorer.sparse; never create a model request for an ignored cell.
    flat = keys.ravel()
    unique, restore = np.unique(flat, return_inverse=True)
    requests = [(int(r), tiles[int(c)]) for r,c in zip(*np.divmod(unique,len(tiles)))]
    logits = scorer.sparse(requests,row_cap=cfg['gradient_row_cap']).float()
    z = logits.index_select(0,torch.as_tensor(restore,device=logits.device)).reshape(keys.shape)
    return z, len(unique)


def split_grid(z, cfg=None):
    if cfg and partial_episode(cfg):
        m = cfg['anchor_only_recordings_per_label']
        return z[:,:m],z[:,m:].reshape(z.size(0),m,cfg['top_k'])
    if cfg and 'anchor_only_recordings_per_label' in cfg:
        m,k = cfg['anchor_only_recordings_per_label'],cfg['top_k']
        return z[:,:m], z[:,m:].reshape(z.size(0),(k+1)*m,k)
    if z.shape[1]!=z.shape[2] or z.shape[1]<2:
        raise ValueError('one recording per nominated card required')
    size = z.shape[1]
    mask = ~torch.eye(size, dtype=torch.bool, device=z.device)
    return z.diagonal(dim1=1,dim2=2), z[:,mask].reshape(z.shape[0],size,size-1)


def objective(z, cfg, macro, threshold=None, *, template_loss=None):
    if partial_episode(cfg):
        if threshold is not None:
            raise ValueError('unexpected threshold for partial order')
        from .partial_order import components
        parts = torch.stack([v.sum()/macro for v in components(z,cfg)])
        if ('paired_template' in cfg) != (template_loss is not None):
            raise ValueError('joint training requires its paired template loss')
        if template_loss is not None:
            parts = torch.cat((parts,template_loss.reshape(1)))
        w = effective_weights(cfg)
        return parts, parts @ parts.new_tensor([w[k] for k in active_terms(cfg)])
    pos, neg = split_grid(z,cfg)
    p = pos.sigmoid()
    negatives = neg.flatten(1)
    # Rank every diagonal over every off-diagonal (including other recordings).
    rank = F.softplus((negatives[:,None,:]-pos[:,:,None])/cfg['rank_temperature']).mean((1,2))
    gap = p.amin(1) - negatives.amax(1).sigmoid()
    # Row: fixed audio, choose rule. Column: fixed rule, choose audio.
    t = cfg['contrast_temperature']
    if 'anchor_only_recordings_per_label' in cfg:
        # Each positive has its own denominator; other same-label positives never compete.
        m = pos.size(1)
        row_nce = F.softplus((neg[:,:m]/t).logsumexp(2)-pos/t)
        # Card A has index zero, so it is the first retained negative on every rival audio.
        col_nce = F.softplus((neg[:,m:,0]/t).logsumexp(1,keepdim=True)-pos/t)
        contrast = .5*(row_nce+col_nce).mean(1)
    else:
        scaled = z/t
        contrast = -.5*(scaled.log_softmax(2).diagonal(dim1=1,dim2=2).mean(1)
                       +scaled.log_softmax(1).diagonal(dim1=1,dim2=2).mean(1))
    values = dict(positive=F.softplus(-pos).mean(1), negative=F.softplus(negatives).mean(1),
                  margin=(cfg['margin']-gap).relu(), ranking=rank,
                  variance=(p-p.mean(1,keepdim=True)).square().mean(1), contrast=contrast)
    keys = active_terms(cfg)
    if 'selection' in keys:
        cut = math.log(threshold/(1-threshold))
        temp = cfg['gate_temperature']
        values['selection'] = F.softplus((cut-pos)/temp).mean(1)+F.softplus((neg.amax(2)-cut)/temp).mean(1)
    elif threshold is not None:
        raise ValueError('threshold supplied to threshold-free training')
    parts = torch.stack([values[k].sum()/macro for k in keys])
    w = effective_weights(cfg)
    return parts, parts @ parts.new_tensor([w[k] for k in keys])


def audit_counts(row, cfg):
    n, k, classes = row['anchors'],cfg['top_k'],cfg['classes']
    cells = n*(k+1)**2
    if 'anchor_only_recordings_per_label' in cfg:
        cells = n*cfg['anchor_only_recordings_per_label']*(1+k*(k+1))
    if partial_episode(cfg):
        cells = n*cfg['anchor_only_recordings_per_label']*(k+1)
        a,b = row['complete_order_count'],row['top1_only_count']
        if not (type(a) is int and type(b) is int and min(a,b)>=0 and a+b<=n
                and 0<=row['mean_weakest_positive']<=row['mean_strongest_positive']<=1):
            raise ValueError('invalid partial order audit')
        if 'margin_mode' in cfg:
            per = cfg['anchor_only_recordings_per_label']**2 * k
            passed, groups, total = (row[key] for key in ('margin_pair_hits','margin_group_hits','margin_pair_total'))
            if (any(type(x) is not int for x in (passed, groups, total)) or total != n*per
                    or not 0 <= groups <= a or not groups*per <= passed <= total-(n-groups)):
                raise ValueError('invalid all-pairs probability margin coverage')
    if 'paired_template' in cfg:
        t = row['template_counts']
        joint = cfg['paired_template'].get('confusion_mode') == 'joint_top_k'
        if (any(type(v) is not int or v<0 for v in t.values()) or
                not (0 if joint else 1) <= t['conf_anchors'] <= n or not 0 <= t['few_anchors'] <= n
                or not t['conf_anchors'] <= t['conf_pairs'] <= k*t['conf_anchors']
                or t['few_pairs'] != t['few_anchors'] or any((t[key]>0) != bool(t['conf_pairs']+t['few_pairs'])
                    for key in ('reference_rows','edited_rows'))):
            raise ValueError('missing or invalid paired template exposure')
        if joint:
            g, protect, hits = t['conf_anchors'], t['conf_groups_protected'], t['conf_group_hits']
            if (t['conf_pairs'] != k*g or t['conf_protected'] != k*protect
                    or not hits <= protect <= g or t['conf_group_hits_current_reachable'] != hits
                    or not k*hits <= t['conf_joint_hits'] <= k*g-(g-hits)):
                raise ValueError('invalid joint exclusion counts')
            for field in ('current_reachable','initial_reachable'):
                reachable, overlap = t['conf_groups_'+field], t['conf_group_hits_'+field]
                if (not 0 <= reachable <= g or not k*reachable <= t['conf_'+field] <= k*g-(g-reachable)
                        or not max(0,hits+reachable-g) <= overlap <= min(hits,reachable)):
                    raise ValueError('invalid joint exclusion reachability')
        for prefix in ('conf_', 'few_'):
            if not (t[prefix+'joint_hits'] <= min(t[prefix+'margin_hits'],t[prefix+'protected'])
                    and max(t[prefix+j] for j in ('margin_hits','protected','current_reachable','initial_reachable')) <= t[prefix+'pairs']):
                raise ValueError('invalid paired template success counts')
    if 'select_role_weights' in cfg and not math.isclose(
            row['select_supervised_contribution'],
            sum(effective_weights(cfg)[k]*row[k] for k in ('positive_consistency','select_bce')),
            rel_tol=1e-6,abs_tol=1e-8):
        raise ValueError('incorrect Select supervision contribution')
    if (row['top_k'] != k or row['candidate_width'] != classes-1 or
            row['rerank_forward_pairs'] != n*(classes-1) or row['nominated_pairs'] != n*(classes-1)
            or not 0 < row['grad_forward_pairs'] <= cells or row['loss_pairs'] != cells):
        raise ValueError('incomplete Cartesian recording × card coverage')
