"""Extended public action menu for the scale population, isolated from the v3 core."""
from functools import lru_cache

import decision_rules_v3 as core
from decision_rules_v3 import localized

VERSION = "continuous-scale-v1"
FACTS = dict(core.FACTS)
ACTIONS = dict(core.ACTIONS)
RULES = dict(core.RULES)
for entity, en, zh in (("alarm","alarm","闹钟"),("timer","timer","计时器"),("reminder","reminder","提醒")):
    check=f"{entity}.find_matches"
    FACTS[check]=(f"Locate the {en} to remove|查找要删除的{zh}",
                  f"Exactly one matching {en} exists.|恰有一个匹配的{zh}。",
                  f"Two distinct {en}s meet the spoken description.|有两个不同的{zh}符合描述。")
    remove=f"{entity}.delete"; ask=f"{entity}.ask_which"
    ACTIONS[remove]=f"Remove the matching {en}|删除匹配的{zh}"
    ACTIONS[ask]=f"Ask which of the matching {en}s to remove|请用户选择要删除的{zh}"
    RULES[f"scale_delete_{entity}"]=((check,),check,(remove,),(ask,))
    if entity != "reminder":
        check=f"{entity}.check_equivalent"
        FACTS[check]=(f"Check for an equivalent active {en}|检查是否存在等价有效{zh}",
                      f"No equivalent active {en} exists.|尚无等价的有效{zh}。",
                      f"An equivalent {en} is already active.|已有等价的有效{zh}。")
        create=f"{entity}.create"; ask=f"{entity}.confirm_duplicate"
        ACTIONS[create]=f"Create the requested {en}|创建指定{zh}"
        ACTIONS[ask]=f"Ask whether to create an additional {en}|询问是否仍需再建一个{zh}"
        RULES[f"scale_create_{entity}"]=((check,),check,(create,),(ask,))
ACTIONS["message.send"]="Send the requested message to the matched recipient|将指定消息发送给匹配的收件人"
RULES["scale_send_message"]=(("directory.search",),"directory.search",("message.send",),("contact.ask",))
for policy,check,en,zh,yes,no,accept,accept_label,other,other_label in (
    ("scale_install_app","app.inventory","Check whether the requested app is installed","查询指定应用是否已安装",
     "The requested app is absent.|指定应用尚未安装。","The requested version is already installed.|指定版本已安装。",
     "app.install","Install the requested app|安装指定应用","app.keep","Keep and acknowledge the installed version|保留并告知已有版本"),
    ("scale_reboot_device","device.update_status","Check whether the device can be restarted safely","查询设备是否可以重启",
     "No protected update is running.|没有不可中断的更新。","A non-interruptible firmware update is running.|固件更新正处于不可中断阶段。",
     "device.reboot","Restart the device|重启设备","device.defer","Defer restarting until the update completes|推迟重启至更新完成"),
    ("scale_start_cleaning","cleaner.readiness","Check the cleaning robot's readiness","查询清扫机器人状态",
     "The robot has sufficient charge and is ready.|电量足够，机器人可清扫。","Charge is insufficient; the dock is available.|电量不足，充电座可用。",
     "cleaner.start","Start the requested cleaning|开始清扫","cleaner.dock","Send the robot to charge first|先让机器人回充"),
    ("scale_network_speed_test","network.metering","Check whether traffic is metered","查询网络是否计量收费",
     "The connection is unmetered.|连接不按流量收费。","The connection is metered.|连接按流量收费。",
     "network.test","Start the speed test|启动测速","network.ask_consent","Ask before consuming metered data|先询问是否接受消耗计费流量"),
):
    FACTS[check]=(en+"|"+zh,yes,no)
    ACTIONS[accept],ACTIONS[other]=accept_label,other_label
    RULES[policy]=((check,),check,(accept,),(other,))
PUBLIC_POLICY="|".join((core.PUBLIC_POLICY.split("|")[0]+" Confirm before duplicating an active alarm or timer. "
    "For removal, delete a unique match and clarify multiple matches. Send a message only to an unambiguous recipient. "
    "Keep an installed app; defer restarting during a protected update; charge before cleaning if necessary; request consent before a metered speed test.",
    core.PUBLIC_POLICY.split("|")[1]+" 已有等价闹钟或计时器时，先询问是否另建。删除时只直接删除唯一匹配，多项匹配先澄清。仅向唯一匹配的收件人发送消息。"
    "保留已安装的指定版本。不可中断更新期间推迟重启。清扫前电量不足先回充。计费网络测速前先征求同意。"))


@lru_cache(maxsize=6)
def menu(stage,lang):
    options=({k:v[0] for k,v in FACTS.items() if k!="calculate_commute"} if stage==0 else
             dict(ACTIONS,calculate_commute=FACTS["calculate_commute"][0]) if stage==1 else ACTIONS)
    return {k:localized(v,lang) for k,v in options.items()}


def target_path(policy,world):
    checks, variable, *targets=RULES[policy]
    if variable=="calculate_commute":
        return [checks, ("calculate_commute",), targets[world]]
    return [checks, targets[world]]
