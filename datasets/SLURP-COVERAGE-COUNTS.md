# SLURP 分类别覆盖

各列均按不同原句录音计数。训练与测试各面板的正例列互斥，开发列为所有开发面板之和。
错项列统计该类别作为错误意图或错误绑定类型出现的录音数。单纯从整帧删掉正确绑定归入漏配列。
值为 0 表示该版本缺少相应证据。每种意图与槽位类型组合的支持度可在数据包 coverage.json 的 intent_slot_positive 中查到。

## 意图

| 官方类别 | Train 业务 | Train 辅助 | Devel | Test 主 | Test 业务扩展 | Test 辅助 | Train 错项 | Test 错项 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| alarm/query | 0 | 115 | 1 | 0 | 0 | 10 | 0 | 0 |
| alarm/remove | 41 | 26 | 2 | 1 | 0 | 2 | 0 | 0 |
| alarm/set | 123 | 29 | 5 | 14 | 0 | 1 | 39 | 3 |
| audio/volume_down | 7 | 41 | 1 | 0 | 0 | 3 | 0 | 0 |
| audio/volume_mute | 23 | 75 | 3 | 0 | 0 | 5 | 0 | 0 |
| audio/volume_other | 1 | 17 | 0 | 0 | 1 | 0 | 0 | 0 |
| audio/volume_up | 19 | 74 | 2 | 0 | 0 | 4 | 0 | 0 |
| calendar/query | 0 | 434 | 13 | 0 | 0 | 43 | 0 | 0 |
| calendar/remove | 113 | 115 | 8 | 18 | 0 | 8 | 0 | 0 |
| calendar/set | 444 | 98 | 6 | 32 | 0 | 10 | 12 | 1 |
| cooking/query | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| cooking/recipe | 0 | 144 | 5 | 0 | 0 | 18 | 0 | 0 |
| datetime/convert | 0 | 27 | 2 | 0 | 0 | 5 | 0 | 0 |
| datetime/query | 0 | 268 | 4 | 0 | 0 | 29 | 0 | 0 |
| email/addcontact | 5 | 20 | 1 | 1 | 0 | 1 | 0 | 0 |
| email/query | 0 | 276 | 9 | 0 | 0 | 32 | 0 | 0 |
| email/querycontact | 0 | 94 | 2 | 0 | 0 | 2 | 0 | 0 |
| email/sendemail | 160 | 60 | 8 | 17 | 0 | 8 | 1 | 0 |
| general/greet | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 |
| general/joke | 0 | 51 | 1 | 0 | 0 | 7 | 0 | 0 |
| general/quirky | 0 | 360 | 10 | 0 | 0 | 40 | 0 | 0 |
| iot/cleaning | 69 | 9 | 3 | 12 | 0 | 1 | 0 | 0 |
| iot/coffee | 27 | 50 | 3 | 6 | 0 | 7 | 0 | 0 |
| iot/hue_lightchange | 76 | 16 | 2 | 4 | 0 | 2 | 0 | 0 |
| iot/hue_lightdim | 21 | 40 | 3 | 1 | 0 | 6 | 0 | 0 |
| iot/hue_lightoff | 81 | 37 | 1 | 11 | 0 | 9 | 1 | 0 |
| iot/hue_lighton | 6 | 12 | 0 | 0 | 0 | 1 | 0 | 0 |
| iot/hue_lightup | 19 | 39 | 1 | 0 | 0 | 6 | 0 | 0 |
| iot/wemo_off | 14 | 8 | 0 | 1 | 0 | 2 | 0 | 0 |
| iot/wemo_on | 20 | 9 | 0 | 4 | 0 | 0 | 0 | 0 |
| lists/createoradd | 58 | 72 | 5 | 8 | 0 | 6 | 0 | 0 |
| lists/query | 0 | 150 | 10 | 0 | 0 | 16 | 0 | 0 |
| lists/remove | 59 | 66 | 2 | 7 | 0 | 8 | 0 | 0 |
| music/dislikeness | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| music/likeness | 0 | 83 | 2 | 0 | 0 | 15 | 0 | 0 |
| music/query | 0 | 113 | 4 | 0 | 0 | 12 | 0 | 0 |
| music/settings | 29 | 5 | 1 | 0 | 1 | 0 | 0 | 0 |
| news/query | 0 | 365 | 5 | 0 | 0 | 36 | 0 | 0 |
| play/audiobook | 118 | 18 | 4 | 0 | 11 | 3 | 0 | 0 |
| play/game | 62 | 18 | 3 | 0 | 11 | 3 | 0 | 0 |
| play/music | 352 | 114 | 18 | 0 | 29 | 10 | 13 | 1 |
| play/podcasts | 94 | 47 | 0 | 0 | 13 | 2 | 0 | 0 |
| play/radio | 112 | 68 | 5 | 0 | 10 | 6 | 0 | 0 |
| qa/currency | 0 | 71 | 4 | 0 | 0 | 8 | 0 | 0 |
| qa/definition | 0 | 185 | 8 | 0 | 0 | 21 | 0 | 0 |
| qa/factoid | 0 | 368 | 10 | 0 | 0 | 23 | 0 | 0 |
| qa/maths | 0 | 59 | 1 | 0 | 0 | 4 | 0 | 0 |
| qa/stock | 0 | 84 | 2 | 0 | 0 | 8 | 0 | 0 |
| recommendation/events | 0 | 127 | 4 | 0 | 0 | 9 | 0 | 0 |
| recommendation/locations | 0 | 107 | 2 | 0 | 0 | 7 | 0 | 0 |
| recommendation/movies | 0 | 42 | 2 | 0 | 0 | 6 | 0 | 0 |
| social/post | 142 | 24 | 6 | 0 | 12 | 1 | 0 | 0 |
| social/query | 0 | 82 | 0 | 0 | 0 | 6 | 0 | 0 |
| takeaway/order | 70 | 7 | 2 | 5 | 0 | 0 | 0 | 0 |
| takeaway/query | 0 | 80 | 2 | 0 | 0 | 11 | 0 | 0 |
| transport/query | 0 | 141 | 3 | 0 | 0 | 16 | 0 | 0 |
| transport/taxi | 70 | 2 | 4 | 6 | 0 | 0 | 0 | 0 |
| transport/ticket | 68 | 7 | 3 | 0 | 7 | 0 | 0 | 0 |
| transport/traffic | 0 | 82 | 3 | 0 | 0 | 5 | 0 | 0 |
| weather/query | 0 | 424 | 10 | 0 | 0 | 47 | 0 | 0 |

## 槽位类型

| 官方类别 | Train 业务 | Train 辅助 | Devel | Test 主 | Test 业务扩展 | Test 辅助 | Train 错项 | Test 错项 | Train 漏配 | Test 漏配 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alarm_type | 6 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 3 | 1 |
| app_name | 24 | 3 | 1 | 0 | 1 | 0 | 0 | 0 | 27 | 1 |
| artist_name | 125 | 23 | 3 | 0 | 10 | 1 | 22 | 1 | 148 | 11 |
| audiobook_author | 5 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 5 | 0 |
| audiobook_name | 63 | 0 | 3 | 0 | 6 | 0 | 3 | 0 | 63 | 6 |
| business_name | 114 | 90 | 5 | 1 | 7 | 11 | 13 | 0 | 204 | 19 |
| business_type | 8 | 108 | 2 | 1 | 0 | 5 | 0 | 0 | 59 | 3 |
| change_amount | 42 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 42 | 2 |
| coffee_type | 11 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 11 | 0 |
| color_type | 69 | 0 | 2 | 3 | 0 | 0 | 0 | 0 | 69 | 3 |
| cooking_type | 0 | 12 | 1 | 0 | 0 | 2 | 0 | 0 | 11 | 1 |
| currency_name | 0 | 54 | 2 | 0 | 0 | 7 | 0 | 0 | 54 | 7 |
| date | 465 | 756 | 31 | 34 | 1 | 79 | 181 | 16 | 1221 | 114 |
| definition_word | 0 | 150 | 7 | 0 | 0 | 19 | 0 | 0 | 150 | 19 |
| device_type | 144 | 4 | 3 | 16 | 0 | 0 | 0 | 0 | 31 | 1 |
| drink_type | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| email_address | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| email_folder | 0 | 18 | 1 | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| event_name | 443 | 220 | 16 | 40 | 0 | 27 | 46 | 4 | 663 | 67 |
| food_type | 46 | 139 | 5 | 3 | 0 | 10 | 13 | 0 | 185 | 13 |
| game_name | 61 | 0 | 2 | 0 | 11 | 0 | 0 | 0 | 61 | 11 |
| game_type | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| general_frequency | 54 | 5 | 0 | 3 | 0 | 2 | 0 | 0 | 59 | 5 |
| house_place | 144 | 1 | 2 | 17 | 0 | 0 | 0 | 0 | 131 | 16 |
| ingredient | 0 | 13 | 0 | 1 | 0 | 1 | 0 | 0 | 13 | 2 |
| joke_type | 0 | 24 | 1 | 0 | 0 | 4 | 0 | 0 | 3 | 0 |
| list_name | 104 | 39 | 8 | 14 | 0 | 4 | 0 | 0 | 17 | 3 |
| meal_type | 31 | 12 | 2 | 5 | 0 | 1 | 0 | 0 | 40 | 5 |
| media_type | 181 | 139 | 5 | 1 | 16 | 15 | 0 | 0 | 139 | 13 |
| movie_name | 3 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| movie_type | 0 | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 4 | 0 |
| music_album | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| music_descriptor | 30 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| music_genre | 120 | 14 | 7 | 0 | 9 | 0 | 0 | 0 | 134 | 9 |
| news_topic | 0 | 137 | 4 | 0 | 0 | 11 | 0 | 0 | 137 | 11 |
| order_type | 21 | 38 | 3 | 3 | 0 | 5 | 0 | 0 | 40 | 3 |
| person | 213 | 310 | 9 | 17 | 1 | 24 | 46 | 4 | 522 | 42 |
| personal_info | 5 | 47 | 1 | 0 | 0 | 0 | 0 | 0 | 48 | 0 |
| place_name | 97 | 540 | 12 | 5 | 4 | 55 | 0 | 0 | 637 | 63 |
| player_setting | 126 | 2 | 4 | 0 | 13 | 0 | 0 | 0 | 89 | 10 |
| playlist_name | 43 | 0 | 0 | 0 | 6 | 1 | 0 | 0 | 43 | 7 |
| podcast_descriptor | 48 | 0 | 0 | 0 | 8 | 0 | 0 | 0 | 14 | 2 |
| podcast_name | 35 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 35 | 3 |
| radio_name | 74 | 0 | 1 | 0 | 8 | 0 | 0 | 0 | 74 | 8 |
| relation | 112 | 49 | 3 | 12 | 0 | 5 | 0 | 0 | 95 | 5 |
| song_name | 80 | 2 | 1 | 0 | 5 | 0 | 22 | 1 | 82 | 5 |
| sport_type | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| time | 392 | 142 | 12 | 35 | 2 | 20 | 157 | 15 | 534 | 57 |
| time_zone | 0 | 23 | 2 | 0 | 0 | 1 | 0 | 0 | 23 | 1 |
| timeofday | 83 | 95 | 4 | 8 | 0 | 8 | 60 | 6 | 177 | 16 |
| transport_agency | 20 | 0 | 2 | 2 | 0 | 0 | 0 | 0 | 20 | 2 |
| transport_descriptor | 5 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 5 | 1 |
| transport_name | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| transport_type | 120 | 78 | 7 | 4 | 7 | 6 | 0 | 0 | 129 | 12 |
| weather_descriptor | 0 | 231 | 7 | 0 | 0 | 19 | 0 | 0 | 152 | 16 |
