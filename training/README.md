# Training data: what the pipeline got wrong

`misses.jsonl` holds every swear you report from a finished video (one JSON
object per line), made with the review page
(`companion/editor_server.py`, then http://127.0.0.1:47824/review):

| field | meaning |
|---|---|
| `id` | short random id |
| `video` | project folder in `media/` (YouTube id, plus `-start-end` for a section) |
| `start`, `end` | where the swear is heard, in seconds of the video |
| `word` | what was said |
| `kind` | `missed` (not replaced at all), `leftover` (part of it still heard), `false` (replaced, but it wasn't a swear), `other` |
| `note` | anything else (who said it, why it may have been missed) |
| `added`, `by` | when, and who reported it |

Check how many the pipeline catches now (needs the videos processed; add
`--reprocess` to run `offline.py` on each video first with the current code):

```sh
companion/.venv/bin/python companion/tests/misses_check.py [--reprocess]
```

Every change meant to catch more swears should raise that number without
losing a case that was caught before.
