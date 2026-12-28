# YouTube on the TV (stage 1)

KevFLIX can show the real YouTube TV page (youtube.com/tv) on the TV. The page runs in ONE background (headless) Chrome on the PC; its
screen is streamed to the KevFLIX app and the TV remote keys are sent back to the page. Nothing is shown on the PC: no window, no taskbar
entry, no focus change, no sound, and no operating-system keyboard input (keys go to the page through the DevTools protocol only).

It is OFF by default. Turn it on in `relay-config.json`:

```json
"youtube": { "enabled": true }
```

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. Off: the TV shows no YouTube tile and every `/tv-api/youtube/*` call except `status` is refused (403). |
| `profile_dir` | `C:/KevFLIX-Runtime/youtube-profile` | The dedicated browser profile (never your own Chrome profile; keep it out of `%LOCALAPPDATA%`). |
| `chrome_path` | `""` | Empty = Google Chrome, else Microsoft Edge, from their standard install folders. |
| `idle_seconds` | `120` | Chrome is closed after this long with no TV watching or pressing keys. |
| `grace_seconds` | `5` | The screen capture stops this long after the last TV leaves. |
| `user_agent` / `user_agent_profile` | `""` / `tizen` | The TV user agent that makes youtube.com/tv draw its TV interface (`tizen` or `cobalt`). |
| width, height, jpeg_quality, max_fps | 1920, 1080, 70, 20 | Page layout, JPEG quality and direct menu send limit. Legacy every_nth_frame is ignored for JPEG so single changes reach the TV. |
| `memory_limit_mb` | `3072` | Windows Job Object memory cap for the whole Chrome tree (0 = none). |

Chrome runs at BELOW_NORMAL priority inside a Windows Job Object (it dies with the KevFLIX server), with one renderer process, muted
audio, media-key capture, notifications and permission prompts disabled, and DevTools bound to 127.0.0.1.

Endpoints (all need the paired TV token): `POST /tv-api/youtube/open`, `GET /tv-api/youtube/status`, `POST /tv-api/youtube/key`
(`{"key": "Up|Down|Left|Right|Enter|Back|Play|Pause|PlayPause|FastForward|Rewind", "action": "down|up|press"}`),
`POST /tv-api/youtube/close`, and `GET /tv-api/youtube/screen?ticket=...` (multipart MJPEG; the ticket comes from `open` because an
`<img>` cannot send a token header). On the TV a LONG Back press (0.7 s or more) returns to the KevFLIX home; a short Back goes to YouTube.

## Menu response on Samsung TVs

In automatic mode the TV draws independent JPEGs on a canvas. Remote keys and pictures share
one connection at /tv-api/youtube/ws?ticket=...&format=jpeg. The TV acknowledges each drawn
picture. The PC then samples the newest available frame, skipping stale animations. The menu
starts at up to 1280 x 720 and adapts to transfer and decode time. The page layout stays at
the configured resolution. Playback resolution, the YouTube profile, userscripts and player
handoff are independent of the menu transport.

The youtube-path diagnostic reports direct on this route. If drawing stalls, the TV switches
to another supported route. WebCodecs can decode H.264 when available. The jpeg fallback
requests individual images from /tv-api/youtube/frame, waiting for each image to load.
MediaSource can stall on a menu with irregular frame intervals, so it is only used with
youtube.screen_transport set to video. Setting it to jpeg selects HTTP images only.
Video encoder settings apply only to the optional video route.

## Opening a selection

The TV hands the PC an 11-character video ID. The PC pauses the YouTube page and blocks
its media playback during hand-off. The KevFLIX player opens through `POST /tv-api/open`.
Back, cancellation and ending playback return to the YouTube menu.

For a public recording, yt-dlp resolves the streams with `--skip-download`. The PC prefers
seekable HTTPS tracks and the original audio when identified. It reads short ranges
as needed, including any index data required to seek. The loopback proxy caps each upstream
request at 512 KiB and rejects a server that ignores the requested range. A full file
already in the cache can still play. If a signed stream address expires, both tracks share a fresh lookup. Playback resumes at the same byte only when the format and size still match. An unsupported selection reports an error without
starting a whole-file transfer.

The 32-byte `.kvstream` marker gives each playback a separate identity. Signed media
addresses stay in PC memory. Back during lookup cancels the selected resolver. Once a
session exists, Back or page exit stops that session, closes its proxy and removes its
marker. A lost TV connection is cleaned up after at most 30 seconds without a heartbeat,
plus the scheduler interval. Range sessions cannot be queued for background completion.

## Startup and language

* On-demand video starts with **English dub · Auto**. KevFLIX checks spoken dialogue
  even when YouTube labels the video English. English lines keep the original voice.
  Captions are separate. This check can add startup time for English videos.
* The playback bar appears at the start. Press Up or OK to bring it back. Move right
  once from Play to change dubbing with OK. Press Down for the timeline.
  Back closes a submenu first, then returns directly to YouTube from playback.
* If a resource hold prevents dubbing, playback shows the reason. Leave
  automatic retry on, select **Retry dub** to check again, or choose **Original audio**
  for this video. With the shared E1 service installed, dubbing also works with Sem closed.
* Original mode prepares short segments. The defaults require six seconds of contiguous
  playable media, normally two four-second segments.
* Startup normally prepares the current 30-second window and up to two more.
  When all three are confirmed quiet the PC can prepare one more audio window.
  When YouTube supplies a separate audio stream, active dubbed playback can
  use quiet scenes to prepare up to two extra minutes of audio. The video
  queue stays within the original three windows.
  A pause stops further advance requests. Already queued work can finish.
* The automatic dub uses the spoken language and timing of each line. Short
  replies can reuse a clean sample of the same actor in the current window
  when speaker and pitch evidence agree. The translator can use nearby dialogue
  for context. A separate translation file is optional.
* The PC checks each audio channel before playing an opening with the original
  soundtrack. A short read, missing speech scores or possible speech stops
  the check. A fast encoder and enough checked audio to cover the estimated
  wait can allow playback with two contiguous five-second pieces. Otherwise
  the player builds a longer buffer.
* Late translation waits for English by default. Setting
  `tv.original_when_dub_late` to `true` allows original segments during holds.
  Individual lines can still retain their source audio when recognition,
  speaker matching, readback or timing fails.
* The initial stream lookup times out after 15 seconds. This limit only covers
  finding the video and audio streams. Preparing the dub takes additional time.
* Actual live broadcasts use a sliding HLS playlist with original audio. Live broadcasts
  cannot be dubbed or sought. Upcoming and still-processing broadcasts report their state.
  Sign-in-only content is unsupported.

Settings live under `youtube` in `relay-config.json`.

| Setting | Default | Meaning |
|---|---|---|
| `handoff` | `true` | Open picks in the KevFLIX player. |
| `media_dir` | `C:/KevFLIX-Runtime/youtube-media` | Session markers, requested captions and existing media cache. |
| `max_minutes` / `max_height` | `240` / `1080` | Recording duration limit and preferred source height cap. |
| `max_cache_gb` | `30` | Legacy media cache size setting. |
| `node_path` | empty | Use Node on PATH unless a path is provided. |
| `stream` / `stream_foreign` | `true` / `false` | Legacy cached-file settings. Neither disables range playback for a new selection. |
| `stream_segment_seconds` / `stream_start_seconds` / `stream_ahead_seconds` | `4` / `6` / `48` | Original mode segment, initial lead and preparation horizon. |
| `stream_max_height` | `2160` | Original profile output height cap. |
| `stream_maxrate` / `stream_bufsize` | automatic | Use the library rate settings by default. |
| `open_wait_seconds` | `1.5` | Maximum wait per open request for a state change. |
| `live` | `true` | Allow broadcasts. |
| `live_segment_seconds` / `live_list_size` / `live_start_segments` | `2` / `8` / `2` | Broadcast segment duration, sliding window count and startup count. |
| `live_max_height` / `live_maxrate` / `live_bufsize` | `1080` / `6M` / `12M` | Broadcast output limits. |

Install yt-dlp into the project's own Python environment (the one named by the top-level `python` setting) and keep Node.js installed:

```
<project python> -m pip install -U "yt-dlp[default]"
```

`[default]` brings the EJS solver package (`yt-dlp-ejs`) that yt-dlp needs together with a JavaScript runtime. YouTube changes its site often; when
stream resolution fails with yt-dlp errors, check the installed version and update it with the same command.

## Userscripts (ad blocking and other page add-ons)

`youtube.userscripts` is a list of JavaScript files that the PC-side Chrome runs in the YouTube TV page. By default (`youtube.userscripts_when: "ready"`)
each file is evaluated through the browser's debugging connection when the page's DOMContentLoaded fires, because scripts written for TizenBrew
(for example TizenTube) do nothing when they run at document start; `"start"` injects the file before the page's own scripts. A missing or
oversized (> 4 MB) file is skipped with a log line and never stops the page from opening.

Third-party scripts are NOT part of this repository. TizenTube (`@foxreis/tizentube`, GPL-3.0-only, https://github.com/reisxd/TizenTube) provides ad
blocking and SponsorBlock by rewriting the page's own data; download its `dist/userScript.js` from npm yourself, keep it with its LICENSE outside the
repository (the reference install uses `C:/KevFLIX-Runtime/youtube-mods/tizentube/`), and list its path in `youtube.userscripts`. Running a GPL
script privately on your own PC does not change KevFLIX's own licence; do not redistribute it inside a KevFLIX release.

## Local Russian speech corrections

When you hear the wrong name or word in a streaming YouTube dub, you can supply the Russian words you heard. Save a UTF-8 JSON file next to the server configuration under `russian-corrections/<video_id>.json`. Use the 11-character YouTube video ID with its original capitalization. This example is for a fictional upload.

```json
{
  "video_id": "Fiction_123",
  "corrections": [
    {"at": 21.2, "heard": "Марина", "intended": "Карина"}
  ]
}
```

- `at` is the time of the word in seconds from the beginning of the upload. The time must fall inside the speech cue or within half a second of it.
- `heard` is the recognizer's literal Russian wording. `intended` is the corrected Russian wording. Use up to eight Russian words per field, separated by spaces or hyphens. Leave out punctuation. Only one whole-word match, ignoring case, qualifies. Conflicting edits are skipped.
- Restart the video after editing to create a fresh stream. Removing the file disables the corrections on the next play.
- Corrections affect translation, surrounding dialogue context and shorter takes. The original recognition, source timing and speaker references remain unchanged. Applied changes appear under `russian_corrections` in the local actor receipt. There is no extra recognition pass or subtitle lookup.

These local files stay in your profile. Other uploads of the same film have different IDs and require separate files.

### Reviewing a line after listening

The same local JSON file can include a `reviewed_lines` array. Each entry needs the cue start time in seconds as `at` and the whole recognized speech as `source`. Use `english` for a concise spoken translation, or `kind` set to `song` or `dialogue` to correct a song or speech classification. An entry can have both a dialogue classification and wording. These decisions apply only to one matching upload and one unambiguous cue within 0.55 seconds of the recorded start. If recognition or grouping changes, the entry may no longer match.

English wording is checked for obvious meaning errors. It skips automatic rewording. Actor reference, pronunciation, timing and mix checks still apply. Removing an entry and reopening the video restores automatic handling. The file contains local review decisions only and is never used to train a model.

### Rapid exchanges in Russian dialogue

When listening confirms that recognition joined two speakers, set `split_at_word` to the number of words spoken by the first actor. The next word begins a separate cue. Each part keeps its measured word times and can have its own review entry. The split is skipped for uncertain or conflicting boundaries. When a line crosses into a new window, KevFLIX can also recognize an already dubbed prefix and translate the remaining words separately.

To identify an actor in a particular upload, give the matching lines the same integer `actor` from 1 to 128. Set `sample` to `true` on a clean example. A short reply can reuse that example only within the current analysis window, after KevFLIX has verified the sample against the original recording. Set `use_sample` to `true` on a line where the reference contains a second actor and the reviewed example should be preferred. These fields never select an external voice file.

Start a new playback session after editing. A matched English line can still fall back to the original when the spoken take runs long or fails verification.
