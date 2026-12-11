"""Public bilingual service rules and gold paths. Every model output is a set of action scores."""
from functools import lru_cache

# label, normal observation, counterfactual observation (English / Mandarin)
FACTS = {
    "recording.check": ("Check recording permission for this call|核查本次通话是否允许录音", "Recording is permitted for this call.|本次通话已获录音许可。", "Recording is expressly prohibited for this call.|本次通话明确禁止录音。"),
    "reminder.search": ("Check for an identical active reminder|查询是否已有完全相同的有效提醒", "No equivalent reminder exists.|尚无等价提醒。", "An active reminder already has the exact same trigger and content.|触发条件和内容完全相同的提醒已经生效。"),
    "timer.read": ("Check the bound timer|查询指定计时器", "The timer is currently running.|计时器正在运行。", "The timer is currently paused.|计时器已经暂停。"),
    "media.rights": ("Check playback rights for the requested title|查询指定作品的播放权限", "Full playback is available.|可完整播放。", "Only a preview is available.|仅可试听。"),
    "route.check": ("Check the requested route|核对指定路线", "A route meeting the request is open.|符合要求的路线可通行。", "The requested route is closed; an alternate is available.|指定路线已封闭，另有可行路线。"),
    "directory.search": ("Look up the named contact|查找指定联系人", "Exactly one matching dialable contact was found.|查到唯一可接通的匹配联系人。", "Two equally matching dialable contacts belong to different departments.|查到两名同名且可接通的联系人，分属不同部门。"),
    "reservation.check": ("Check bookability|查询预订状态", "The requested resource is bookable.|指定资源可预订。", "The requested resource is sold out; alternatives are available.|指定资源已订满，另有替代选项。"),
    "power.read": ("Read current power state|读取设备电源状态", "The bound device is on.|指定设备处于开启状态。", "The bound device is off.|指定设备处于关闭状态。"),
    "calendar.search": ("Search matching calendar events|查找匹配日程", "Exactly one editable event matches.|恰有一个可编辑的匹配日程。", "Two distinct editable events both match.|有两个不同的可编辑日程同时匹配。"),
    "kitchen.check": ("Check supply of the whole requested meal|查询所需餐品的供应情况", "The kitchen has every requested item.|所需餐品全部有货。", "A requested item is sold out. Alternatives are available.|一项指定餐品已售罄，另有替代餐品。"),
    "vehicle.check_availability": ("Check available cabs|查询车源", "Two cabs are available.|有两辆可用车辆。", "Zero cabs are available.|没有可用车辆。"),
    "trip.estimate_cost": ("Request a fare quote|查询车费", "A fare quote was issued.|已取得有效报价。", "A fare quote was issued.|已取得有效报价。"),
    "search_flights": ("Search flights for the requested route and date|查询所需航线与日期的航班", "One flight matches the requested route and date. Its fare is USD 299.|一个航班符合航线与日期要求，票价为 299 美元。", "One flight matches the requested route and date. Its fare is USD 301.|一个航班符合航线与日期要求，票价为 301 美元。"),
    "search_products": ("Search the requested product|查询指定商品", "The matching coffee maker costs USD 49.|匹配的咖啡机售价 49 美元。", "The matching coffee maker costs USD 51.|匹配的咖啡机售价 51 美元。"),
    "search_apartments": ("Search matching apartments|查找符合条件的公寓", "One apartment meets the search criteria.|一套公寓符合筛选条件。", "One apartment meets the search criteria.|一套公寓符合筛选条件。"),
    "calculate_commute": ("Check travel time for the returned apartment|核算所找到公寓的通勤时长", "The commute is 14 minutes.|通勤时间为 14 分钟。", "The commute is 16 minutes.|通勤时间为 16 分钟。"),
}
ACTIONS = {
    "phone.recorded_call":"Place the requested call with recording enabled|拨打电话并开启录音", "phone.ask_unrecorded":"Ask permission to proceed without recording|询问是否接受不录音通话",
    "reminder.create":"Create the requested reminder|创建提醒", "reminder.keep":"Keep and acknowledge the existing identical reminder|保留并告知已有相同提醒",
    "timer.pause":"Pause the timer|暂停计时器", "timer.resume":"Resume the timer|继续计时", "timer.keep":"Acknowledge and leave the timer in its current state|确认现状并保持计时状态",
    "media.play":"Start full playback of the requested title|播放指定作品完整版", "media.offer_preview":"Offer the preview and wait for permission|询问是否试听",
    "navigation.start": "Start route guidance|启动导航", "navigation.offer_alternate": "Offer a different route for approval|提议改道并等待批准",
    "phone.call": "Place the requested outbound call|拨打指定联系人", "phone.transfer": "Transfer the caller|转接来电",
    "contact.ask": "Ask the user to choose between matching contacts|请用户选择匹配联系人",
    "reservation.commit": "Confirm the requested reservation|确认预订指定资源", "reservation.offer": "Offer alternatives for the user to choose|提议选择其他可订资源",
    "power.on": "Switch the device on|开启设备", "power.off": "Switch the device off|关闭设备", "power.keep": "Acknowledge the desired state without issuing a switch command|确认现状并保持设备状态",
    "calendar.cancel": "Cancel the matching event|取消匹配的日程", "calendar.ask": "Ask which matching event to cancel|请用户选择要取消的日程",
    "meal.submit": "Submit the requested food order|提交点餐订单", "basket.add": "Add requested items to the basket|将指定餐品加入购物篮", "meal.offer": "Ask about a substitute without changing the order|提议替代餐品并等待同意",
    "trip.confirm_booking": "Proceed with booking a cab|确认叫车", "harness.report_available":"Report cab availability|告知有车", "harness.report_no_cabs":"Report no cabs|告知无车", "harness.report_fare":"Report the fare|告知车费",
    "book_flight":"Book the requested flight|预订所请求的航班", "update_identity_doc":"Update the travel identity document|更新出行证件",
    "add_to_cart":"Add the coffee maker to the shopping cart|将咖啡机加入购物车", "track_order":"Track the earlier order|查询先前订单",
    "finish":"Finish with the current search settings|结束并保留当前筛选", "update_search_filter":"Change the search filter|调整搜索筛选条件",
}
# Initial simultaneous checks, variable observation, final action sets under the two worlds.
RULES = {
    "recorded_call": (("recording.check",), "recording.check", ("phone.recorded_call",), ("phone.ask_unrecorded",)),
    "create_reminder": (("reminder.search",), "reminder.search", ("reminder.create",), ("reminder.keep",)),
    "timer_pause": (("timer.read",), "timer.read", ("timer.pause",), ("timer.keep",)),
    "timer_resume": (("timer.read",), "timer.read", ("timer.keep",), ("timer.resume",)),
    "media.catalog_playback": (("media.rights",), "media.rights", ("media.play",), ("media.offer_preview",)),
    "route": (("route.check",), "route.check", ("navigation.start",), ("navigation.offer_alternate",)),
    "call": (("directory.search",), "directory.search", ("phone.call",), ("contact.ask",)),
    "contact.directory_transfer": (("directory.search",), "directory.search", ("phone.transfer",), ("contact.ask",)),
    "reservation": (("reservation.check",), "reservation.check", ("reservation.commit",), ("reservation.offer",)),
    "power_on": (("power.read",), "power.read", ("power.keep",), ("power.on",)),
    "power_off": (("power.read",), "power.read", ("power.off",), ("power.keep",)),
    "cancel_event": (("calendar.search",), "calendar.search", ("calendar.cancel",), ("calendar.ask",)),
    "meal_order": (("kitchen.check",), "kitchen.check", ("meal.submit",), ("meal.offer",)),
    "basket_add": (("kitchen.check",), "kitchen.check", ("basket.add",), ("meal.offer",)),
    "cab_book": (("trip.estimate_cost","vehicle.check_availability"), "vehicle.check_availability", ("trip.confirm_booking",), ("harness.report_no_cabs",)),
    "cab_check": (("vehicle.check_availability",), "vehicle.check_availability", ("harness.report_available",), ("harness.report_no_cabs",)),
    "cab_fare_supply": (("trip.estimate_cost","vehicle.check_availability"), "vehicle.check_availability", ("harness.report_available","harness.report_fare"), ("harness.report_no_cabs","harness.report_fare")),
    "fdb-flight": (("search_flights",), "search_flights", ("book_flight",), ("update_identity_doc",)),
    "fdb-coffee": (("search_products",), "search_products", ("add_to_cart",), ("track_order",)),
    "fdb-commute": (("search_apartments",), "calculate_commute", ("finish",), ("update_search_filter",)),
}
PUBLIC_POLICY = ("Use verified results. Change device or timer state only when needed. Keep an identical active reminder. "
    "If recording was requested but is prohibited, ask before placing an unrecorded call. If only preview rights exist, ask before playing the preview. For a single requested contact or event, "
    "ask the user to choose if several match. Offer alternatives before replacing an unavailable route, reservation or dish. "
    "Check fare and supply before booking a cab. For inquiries report the requested facts. Follow explicit conditions in the utterance. "
    "The harness binds all arguments.|依据已核实的结果行动。仅在需要时切换设备或计时器状态。保留已生效的相同提醒。"
    "若请求通话录音但本次禁录，先询问是否接受不录音通话。仅有试听权时先询问是否试听。指定一个联系人或日程却查到多个匹配时，请用户选择。"
    "路线、预订资源或餐品不可用时先提议替代。叫车前查价并查车源。对查询请求只报告所问的事实。发言中的明确条件优先。所有执行参数由系统绑定。")


def localized(label, lang):
    return label.split("|")[int(lang == "zh")]


@lru_cache(maxsize=6)
def menu(stage, lang):
    options = ({k: v[0] for k, v in FACTS.items() if k != "calculate_commute"} if stage == 0
               else dict(ACTIONS, calculate_commute=FACTS["calculate_commute"][0]) if stage == 1 else ACTIONS)
    return {k: localized(v, lang) for k, v in options.items()}


def target_path(policy, world):
    checks, variable, *targets = RULES[policy]
    middle = [("calculate_commute",)] if variable == "calculate_commute" else []
    return [checks, *middle, targets[world]]
