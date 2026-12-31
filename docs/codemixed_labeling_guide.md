# Independent labeling guide — D6 code-mixed evaluation set

Thank you for helping with this evaluation. You will label **30 short voice-assistant commands** on your own.

## Independence rules

- Use only `blind30.jsonl`, this guide, and `independent_labels.template.jsonl`.
- Do not look at the project owner's labels, model outputs, repository, or chat discussions about labels.
- Do not use AI tools to generate labels.
- Finish all 30 labels before discussing them with the project owner.

## Input

`blind30.jsonl` has 30 lines in this shape:

    {"id":"cm_123","language":"hinglish","text":"..."}

`language` is `hinglish` (Hindi-English written in Latin letters) or `telugu-english` (Telugu script mixed with English words).

## Output

Save one UTF-8 JSONL file named `independent_labels.jsonl` with exactly 30 lines, one per item:

    {"id":"cm_999","intent":"weather_query","slots":[{"slot":"place_name","value":"Paris"}]}

- Keys must be exactly `id`, `intent`, `slots` — no other keys.
- Copy each `id` exactly from `blind30.jsonl`; include all 30 ids and nothing else.
- `intent`: exactly one name from the 60 intents below.
- `slots`: a list of `{"slot": ..., "value": ...}` objects, or `[]` if there are none.
- `value` must appear exactly in the utterance text: same characters, spacing, and capitalization. For Telugu, copy the exact Telugu characters from the text.
- List slots in the order they appear in the text; do not repeat the same `(slot, value)` pair.
- If no intent fits perfectly, choose the closest allowed intent. Do not invent new labels.
- The JSON example above is format only — do not copy its values.
- `independent_labels.template.jsonl` already contains the 30 ids with empty `intent` and empty `slots`. Fill them in, save as `independent_labels.jsonl`, and look up each id's text in `blind30.jsonl`.

## Intents (60 — use exact spelling)

```text
alarm_query
alarm_remove
alarm_set
audio_volume_down
audio_volume_mute
audio_volume_other
audio_volume_up
calendar_query
calendar_remove
calendar_set
cooking_query
cooking_recipe
datetime_convert
datetime_query
email_addcontact
email_query
email_querycontact
email_sendemail
general_greet
general_joke
general_quirky
iot_cleaning
iot_coffee
iot_hue_lightchange
iot_hue_lightdim
iot_hue_lightoff
iot_hue_lighton
iot_hue_lightup
iot_wemo_off
iot_wemo_on
lists_createoradd
lists_query
lists_remove
music_dislikeness
music_likeness
music_query
music_settings
news_query
play_audiobook
play_game
play_music
play_podcasts
play_radio
qa_currency
qa_definition
qa_factoid
qa_maths
qa_stock
recommendation_events
recommendation_locations
recommendation_movies
social_post
social_query
takeaway_order
takeaway_query
transport_query
transport_taxi
transport_ticket
transport_traffic
weather_query
```

## Slot types (55 — use exact spelling)

```text
alarm_type
app_name
artist_name
audiobook_author
audiobook_name
business_name
business_type
change_amount
coffee_type
color_type
cooking_type
currency_name
date
definition_word
device_type
drink_type
email_address
email_folder
event_name
food_type
game_name
game_type
general_frequency
house_place
ingredient
joke_type
list_name
meal_type
media_type
movie_name
movie_type
music_album
music_descriptor
music_genre
news_topic
order_type
person
personal_info
place_name
player_setting
playlist_name
podcast_descriptor
podcast_name
radio_name
relation
song_name
sport_type
time
time_zone
timeofday
transport_agency
transport_descriptor
transport_name
transport_type
weather_descriptor
```

When finished, return only `independent_labels.jsonl`. Thank you!
