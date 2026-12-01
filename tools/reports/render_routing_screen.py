"""Render paired business outcomes from an independently collected single-fold audit."""
import argparse
import json
from pathlib import Path

from multimodal_jev.baseline import file_hash
from tools.reports.experiment_package import write_wiki


def render(audit):
    rows = audit['exploration']
    candidates = [r['candidate'] for r in rows if r['try_three_folds']]
    if audit['audited'] is not True or candidates != audit['validation_candidates']:
        raise ValueError('inconsistent screen decision')
    base = audit['results']['baseline'][0]
    names = [name for r in rows for name in (r['control'], r['candidate'])]
    if len(names) != len(set(names)) or set(names) != set(audit['results']) - {'baseline'}:
        raise ValueError('incomplete or repeated screen arms')
    lines = ['## 单折探索结论', '',
             '进入三折验证：' + ('、'.join(candidates) if candidates else '无') + '。',
             f"确认人口为源 TRAIN {base['queries']:,} 条；Stage1 答对 {base['correct']} 条，"
             f"接收 {base['accepted']} 条，其中误接 {base['errors']} 条。各臂沿用同一人口与接收名额。", '',
             '| 对照 → 候选 | 误接（对照 → 候选） | 全菜单答对（对照 → 候选） | 候选相对 Stage1 修回 / 新错 | 三折 |',
             '| --- | ---: | ---: | ---: | --- |']
    for r in rows:
        left = audit['results'][r['control']][0]
        m = r['pooled']['metrics']
        if m != audit['results'][r['candidate']][0]:
            raise ValueError('paired and endpoint metrics differ')
        lines.append(f"| {r['control']} → {r['candidate']} | {left['errors']} → {m['errors']} | "
                     f"{left['correct']} → {m['correct']} | {m['fixed']} / {m['lost']} | "
                     f"{'入围' if r['try_three_folds'] else '未入围'} |")
    lines += ['', '固定接收名额时，先在对照名单上替换答案，再按候选置信度更换名单。'
              '两步少错的条数之和等于端到端少错数。正数表示少错，负数表示新增错误。', '',
              '| 候选 | 比较对象 | 换答案少错 | 换名单少错 | 总计少错 | 各换入换出 |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        for name in (row['control'], 'baseline'):
            check = row['pooled']['checks'][name]
            old, new_on_old, new = check['errors']
            if old - new != check['fewer_accepted_errors']:
                raise ValueError('paired error counts differ from endpoint change')
            lines.append(f"| {row['candidate']} | {name} | {old-new_on_old:+d} | "
                         f"{new_on_old-new:+d} | {old-new:+d} | {check['swaps']} |")
    lines += ['', '以下比较均为候选减组内对照。误接按各分层自己的相同接收名额计算，'
              '分层名额的名单可能与全体联合排序不同。真规约 Brier 越低越好；'
              '真收、难负误收用冻结的成员阈值计算。', '',
              '| 候选 | 人口 | 误接（对照 → 候选） | 真规约 Brier 变化 | 真收变化 | 最强错规约误收变化 |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        for key, tag in [('pooled', '全体'), ('real', '真人'), ('synthetic', '合成')]:
            section = audit if key == 'pooled' else audit['strata']['real' if key == 'real' else 'unseen_synthetic']
            left = section['results'][r['control']][0]
            m = r[key]['metrics']
            lines.append(f"| {r['candidate']} | {tag} | {left['errors']} → {m['errors']} | "
                         f"{m['gold_brier']-left['gold_brier']:+.5f} | {m['true_accept']-left['true_accept']:+d} | "
                         f"{m['hard_false']-left['hard_false']:+d} |")
    lines += ['', '这里只判断是否值得复验。源 TRAIN 的榜单变化不证明跨任务收益，'
              '也不能把全菜单答对数的变化全部归因于反事实奖励。']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    sha = file_hash(args.audit)
    result = json.loads(args.receipt.read_bytes())['result']
    if result['status'] != 'audited' or not any(
        e['file'] == args.audit.name and e['sha256'] == sha for e in result['evidence']
    ):
        raise ValueError('audit does not match the root driver receipt')
    before = args.report.read_text()
    marker = '<!-- experiment-package:begin -->'
    start, stop = '<!-- paired-screen:begin -->', '<!-- paired-screen:end -->'
    if before.count(marker) != 1 or before.count(start) != before.count(stop) or before.count(start) > 1:
        raise ValueError('unexpected report layout')
    block = start + '\n' + render(json.loads(args.audit.read_bytes())) + '\n\n审核结果 SHA-256：' + sha + '。\n' + stop
    if start in before:
        prefix, rest = before.split(start, 1)
        _, tail = rest.split(stop, 1)
        after = prefix + block + tail
    else:
        after = before.replace(marker, block + '\n\n' + marker)
    write_wiki(args.report, before, after)


if __name__ == '__main__':
    main()
