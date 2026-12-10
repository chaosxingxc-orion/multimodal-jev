# SLURP：68 类语义规约与 60 类测试菜单

**制作范围：68 类。测试候选：60 类。** 只用源 TRAIN 的文本标注归纳语义规约；模型推理时直接听音频，一次判断一条规约。官方 TEST 保留 13,078 条录音，项目 clean TEST 保留 12,991 条，两者使用同一原生菜单。

TRAIN 共有 109,610 条准入录音、20,599 种规范化措辞。8 个仅 TRAIN 的对话意图合计 24,335 条合成录音，完整保留其卡片及训练身份。

候选数与有金标的类别数不同。封存的 clean TEST 及额外 87 条合并后的官方 TEST 都只有 59 个实际金标类别；`cooking_query` 在二者均为 0 条，在 9,226 条 selection 中为 2 条。仍对每条音频计算全部 60 个候选的概率；clean TEST macro-F1 按 60 类取平均，零支持类记零。官方完整 TEST 独立报告准确率。

## 与 AudioJev 的候选数对照

两者都评意图 Top-1，不要求输出槽位。AudioJev 把一份候选菜单作为一道选择题：[公开接口](https://github.com/SihanLv/AudioJev-Inference/blob/8eeeab5e77d2c410fd6058e7bdf2b4125f11903e/audiojev_inference/api.py#L84-L85)对单题限定 2–36 个候选；[推理后端](https://github.com/SihanLv/AudioJev-Inference/blob/8eeeab5e77d2c410fd6058e7bdf2b4125f11903e/audiojev_inference/backend.py#L93-L96)要求 36 个互不相同的单 token 位置标签。36 是该版本原生 Choice 接口的上限，不能直接提交一道 60 选 1 的题。我们的接口对每个「录音、规约」配对独立打分，再在完整菜单取最高分；[222/223 的评测](JEV-223-post-update-mean-hidden.md)已在每条录音上比较 60 个候选，代价是每条录音需要计算 60 个配对分数。

[AudioJev 表 1](https://arxiv.org/html/2610.01293v1#S5.T1)的 95.14% 是从官方 TRAIN 按说话人留出的 384 个音源上的 8 选 1；[表 11](https://arxiv.org/html/2610.01293v1#A4.T11)的 Publisher SLURP 91.89% 是官方 TEST 中 512 条录音的 8、36 候选汇总。能直接确认的是菜单容量差异；准确率对照须固定相同录音和逐题候选。若对 60 类先检索或分组再用 AudioJev 决选，应单列为另一套评测流程。

## 规约明细

下表的“邻类”按方向列出通过 TRAIN 双侧证据核对的类别。A 的规约提及 B，不代表 B 的规约也一定提及 A。破折号表示没有通过本版准入的边界；不能据此断言两个意图容易或不容易区分。测试卡仅呈现当前菜单内的邻类。模型接收的准确英文卡面、证据计数和未决说明见[冻结母库](../../configs/tasks/slurp/train-derived-68-cards-v1.json)，顺序见[测试菜单](../../configs/tasks/slurp/native-clean-60-menu.json)。

| 意图 | 范围 | 成员定义（模型卡面的原文） | TRAIN 有向邻类 | TRAIN 录音 / 不同措辞 |
| --- | --- | --- | --- | ---: |
| `alarm_query` | 训练、测试 | Check which alarms already exist, or when one will ring. | `alarm_set`, `alarm_remove` | 900 / 132 |
| `alarm_remove` | 训练、测试 | Cancel a scheduled alarm so it will not ring. | `alarm_set`, `alarm_query` | 437 / 82 |
| `alarm_set` | 训练、测试 | Make a new alarm ring or wake someone at a requested time. | `alarm_query`, `calendar_set` | 1,105 / 204 |
| `audio_volume_down` | 训练、测试 | Make the audio quieter while keeping it audible. | `audio_volume_mute`, `audio_volume_up` | 414 / 51 |
| `audio_volume_mute` | 训练、测试 | Silence the sound, including muting it temporarily. | `audio_volume_down` | 824 / 114 |
| `audio_volume_other` | 训练、测试 | Inspect or adjust the volume without specifying louder, quieter or mute. | `audio_volume_up`, `audio_volume_down` | 115 / 15 |
| `audio_volume_up` | 训练、测试 | Increase the audible level of speech, speakers or music. | `audio_volume_down`, `iot_hue_lightup` | 761 / 101 |
| `calendar_query` | 训练、测试 | Find out which appointments are already scheduled, or when one takes place. | `calendar_set`, `recommendation_events` | 3,227 / 693 |
| `calendar_remove` | 训练、测试 | Delete or cancel an entry or reminder on the user's schedule. | `calendar_set`, `alarm_remove` | 1,679 / 360 |
| `calendar_set` | 训练、测试 | Put a meeting, event or reminder on the user's schedule. | `calendar_query`, `alarm_set` | 4,504 / 1,005 |
| `cooking_query` | 训练、测试 | Ask for help with a cooking question, such as a possible ingredient substitution. | — | 23 / 5 |
| `cooking_recipe` | 训练、测试 | Ask how to prepare a dish, for a recipe, or for a step in its preparation. | — | 1,266 / 284 |
| `datetime_convert` | 训练、测试 | Relate two time frames: convert a clock time or find the difference between zones. | — | 324 / 67 |
| `datetime_query` | 训练、测试 | Ask what time, date or day it is, possibly in one place. | — | 2,321 / 422 |
| `email_addcontact` | 训练、测试 | Save a new person or address in the contact book. | — | 695 / 92 |
| `email_query` | 训练、测试 | Check the inbox, read an email or find messages from a sender. | `email_sendemail`, `email_querycontact` | 6,247 / 773 |
| `email_querycontact` | 训练、测试 | Look up a person's saved contact details, such as a phone number or address. | `email_query` | 1,748 / 223 |
| `email_sendemail` | 训练、测试 | Compose, send or reply to a message by email. | `email_query`, `social_post` | 5,352 / 712 |
| `general_greet` | 训练、测试 | Greet the assistant or open with a conventional social check-in. | `general_quirky` | 159 / 24 |
| `general_joke` | 训练、测试 | Ask for a joke or for the assistant to tell something funny. | — | 503 / 84 |
| `general_quirky` | 训练、测试 | Engage the assistant in personal or playful conversation. | `qa_factoid` | 3,833 / 802 |
| `iot_cleaning` | 训练、测试 | Start or control cleaning by a vacuum or cleaning robot. | `iot_wemo_on` | 546 / 117 |
| `iot_coffee` | 训练、测试 | Have coffee prepared or operate the coffee maker. | `takeaway_order`, `iot_wemo_on` | 683 / 147 |
| `iot_hue_lightchange` | 训练、测试 | Change a light's colour, or inquire about its available colours. | `iot_hue_lightdim`, `iot_hue_lightup` | 794 / 168 |
| `iot_hue_lightdim` | 训练、测试 | Reduce brightness while leaving illumination on. | `iot_hue_lightoff`, `iot_hue_lightup` | 579 / 100 |
| `iot_hue_lightoff` | 训练、测试 | Switch off a lamp or lights. | `iot_hue_lightdim`, `iot_wemo_off` | 995 / 183 |
| `iot_hue_lighton` | 训练、测试 | Switch on a lamp or lights. | `iot_hue_lightup`, `iot_wemo_on` | 120 / 29 |
| `iot_hue_lightup` | 训练、测试 | Increase the brightness of the lights. | `iot_hue_lighton`, `iot_hue_lightdim` | 454 / 99 |
| `iot_wemo_off` | 训练、测试 | Disable power to a smart plug or its connected appliance. | `iot_wemo_on`, `iot_hue_lightoff` | 291 / 68 |
| `iot_wemo_on` | 训练、测试 | Enable power to a smart plug or its connected appliance. | `iot_wemo_off`, `iot_hue_lighton` | 307 / 64 |
| `lists_createoradd` | 训练、测试 | Create a list or put another item on a list. | `lists_query`, `lists_remove` | 981 / 210 |
| `lists_query` | 训练、测试 | Read back a list, inspect its items or ask which lists exist. | `lists_createoradd`, `lists_remove` | 1,152 / 251 |
| `lists_remove` | 训练、测试 | Remove an item from a list or delete the list itself. | `lists_createoradd`, `lists_query` | 918 / 210 |
| `music_dislikeness` | 训练、测试 | Express a negative preference for the music or ask not to hear it again. | `music_likeness`, `music_settings` | 101 / 18 |
| `music_likeness` | 训练、测试 | Express liking for music, rate it favourably or mark it as a favourite. | `music_dislikeness`, `play_music` | 648 / 142 |
| `music_query` | 训练、测试 | Ask what music is playing or identify a song or its performer. | `play_music` | 899 / 183 |
| `music_settings` | 训练、测试 | Change playback behaviour, such as shuffle or repeat. | `play_music` | 269 / 58 |
| `news_query` | 训练、测试 | Request headlines, a news report or current coverage of a topic. | `qa_factoid`, `social_query` | 2,879 / 642 |
| `play_audiobook` | 训练、测试 | Play, resume or navigate a spoken book. | `play_podcasts`, `play_music` | 1,091 / 149 |
| `play_game` | 训练、测试 | Start a game or ask the assistant to play with the user. | `play_music`, `general_quirky` | 700 / 158 |
| `play_music` | 训练、测试 | Request playback of a song, artist or playlist. | `music_query`, `play_radio` | 3,916 / 850 |
| `play_podcasts` | 训练、测试 | Play a podcast or move to another episode of it. | `play_audiobook`, `play_radio` | 1,097 / 243 |
| `play_radio` | 训练、测试 | Tune to a radio station or play a broadcast. | `play_music`, `play_podcasts` | 1,664 / 376 |
| `qa_currency` | 训练、测试 | Ask for an exchange rate or convert money between currencies. | `qa_stock`, `qa_maths` | 1,662 / 285 |
| `qa_definition` | 训练、测试 | Ask for the meaning or definition of a word or concept. | `qa_factoid` | 2,367 / 422 |
| `qa_factoid` | 训练、测试 | Request a specific fact, such as a birthplace, location or historical detail. | `qa_definition`, `news_query` | 5,079 / 870 |
| `qa_maths` | 训练、测试 | Ask for the result of an arithmetic operation or numerical calculation. | `qa_currency`, `qa_factoid` | 532 / 115 |
| `qa_stock` | 训练、测试 | Ask about a share price, a market quote or the stock market. | `qa_currency`, `news_query` | 1,643 / 244 |
| `recommendation_events` | 训练、测试 | Find public events or activities to attend in a place or time window. | `calendar_query`, `recommendation_locations` | 1,180 / 244 |
| `recommendation_locations` | 训练、测试 | Find a suitable place, shop or restaurant to visit. | `recommendation_events`, `takeaway_order` | 1,033 / 228 |
| `recommendation_movies` | 训练、测试 | Seek a film suggestion or ask which films are showing. | `recommendation_events`, `recommendation_locations` | 384 / 90 |
| `social_post` | 训练、测试 | Publish a status, tweet or complaint to a social channel. | `social_query`, `email_sendemail` | 4,218 / 566 |
| `social_query` | 训练、测试 | Read social updates, posts or trends on a social channel. | `social_post`, `news_query` | 1,491 / 188 |
| `takeaway_order` | 训练、测试 | Place an order for prepared food to collect or have delivered. | `takeaway_query`, `recommendation_locations` | 673 / 156 |
| `takeaway_query` | 训练、测试 | Ask whether delivery is available or where an existing food order is. | `takeaway_order` | 658 / 145 |
| `transport_query` | 训练、测试 | Look up directions, a route or timetable. | `transport_ticket`, `transport_traffic` | 1,251 / 289 |
| `transport_taxi` | 训练、测试 | Call or reserve a taxi or rideshare. | `transport_ticket`, `transport_query` | 651 / 133 |
| `transport_ticket` | 训练、测试 | Obtain or reserve a ticket for a journey. | `transport_query`, `transport_taxi` | 844 / 161 |
| `transport_traffic` | 训练、测试 | Ask about traffic conditions, delays or congestion on a route. | `transport_query` | 672 / 143 |
| `weather_query` | 训练、测试 | Ask about weather, temperature, rain or a forecast. | `news_query`, `datetime_query` | 3,416 / 752 |
| `general_affirm` | **仅训练** | Give assent or say that a preceding answer or action is right. | `general_confirm`, `general_praise` | 2,770 / 554 |
| `general_confirm` | **仅训练** | Ask the assistant to verify a prior statement or command. | `general_affirm`, `general_repeat` | 2,750 / 550 |
| `general_negate` | **仅训练** | Reject or correct a previous statement, answer or command. | `general_affirm`, `general_commandstop` | 4,695 / 939 |
| `general_praise` | **仅训练** | Thank or praise the assistant for its response or work. | `general_affirm`, `music_likeness` | 3,925 / 785 |
| `general_dontcare` | **仅训练** | Express indifference or accept any of the offered options. | `general_affirm`, `general_negate` | 2,250 / 450 |
| `general_explain` | **仅训练** | Ask for clarification, rephrasing or a more detailed explanation. | `general_repeat`, `qa_definition` | 3,420 / 684 |
| `general_repeat` | **仅训练** | Ask to hear the same utterance or have the same action repeated. | `general_explain`, `general_confirm` | 2,925 / 585 |
| `general_commandstop` | **仅训练** | Ask the assistant to end the current interaction or stop what it is doing. | `general_negate`, `audio_volume_mute` | 1,600 / 320 |

**如何读证据。** 成员定义覆盖所有类别；词面匹配是证据强度，不是录音级正确率。其中 `cooking_query`、`music_likeness`、`music_settings` 没有同时达到本版全类匹配的最低数量与精度。不把“缺乏全局词面支持”推成“成员定义错误”；也不把只对个别邻类有效的证据推成全局规则。例如 cooking_query 只有 5 种措辞，和食谱请求在 TRAIN 有重叠，本版不提供二者的硬判据。

[TRAIN 构建协议](../../configs/tasks/slurp/train-card-recipe-v1.json) · [两模型对照协议与指标](../../experiments/stage1-card-comparison-211-212.md) · [211 换卡后的实际上下文与错误方向](JEV-212-CARDS-context.md)
