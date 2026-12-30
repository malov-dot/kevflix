# KevFLIX

A separate TV player for local movies, with PC-assisted English dubbing and optional upscaling.

**Development version 0.4.106** · [Windows and TV installation](docs/INSTALL.md)

### Playback changes

- YouTube playback treats temporary gaps in a growing video as buffering and keeps the resume point. Dubbing can separate a rapid question from a different voice and reuse an established actor sample across acoustically consistent replies. Short Hy-MT translations can share a generation call within the existing memory budget.
- Home shows up to three recent YouTube videos with their saved positions. Select one to resume directly in the player. Progress is stored locally on the PC. YouTube menu selections are tracked separately after each host restart.
- YouTube dubbing can reuse a verified actor sample throughout a movie and save separate whispers and shouts when clean examples match. Fast replies get another timing check, and quiet edges on generated speech can be trimmed before speeding up the words.
- KevFLIX cross-checks whispered Russian possessives against word times, grammar, music and speaker turns. Sentence context also helps distinguish a short imperative from a preposition and resolve a misheard oath.
- For a dubbed YouTube movie, open **Captions** and select **English for undubbed lines** or **English dubbing text**. These tracks work without uploaded subtitles. When the original dialogue must stay, the first option shows any available English translation. For missing voice samples, KevFLIX translates up to three additional lines per window once captions are selected and at least 30 seconds are buffered. Earlier gaps can lack text. Uncertain speech and detected songs are excluded. Captions remain off until selected.
- Russian dialogue has more checks for lost commands and incomplete questions. A quick reply can use verified space after it. Where two voice samples match the same speaker, the player can avoid a sample containing neighboring speech. Russian startup can prepare the CPU listener while the translator loads.
- YouTube playback reuses recent byte ranges within one session. The player can start verified instrumental credits while the first dub finishes. It still waits when the available audio cannot cover the expected preparation time.
- Short voice samples can move away from neighboring speech within the same speaker turn. Russian dialogue gets additional checks for dropped details and awkward short questions. A clear take can use available time before KevFLIX tries a shorter translation.
- KevFLIX checks nearby singing, pitch and accompaniment to keep short lyric fragments in the original soundtrack. Spoken dialogue over background music remains eligible for English dubbing. Songs can still be missed when the detector cannot recognize the singing.
- The dub scheduler can move a few unplayed lines earlier to fit a fast reply. It keeps existing English takes and original dialogue out of the way. English playback checks can run on the CPU during analysis of the next scene.
- The YouTube dub checks for a separate reply after a clear pause, even if the speaker detector reused the same label. When the voice match is uncertain, the original line can still play.
- Automatic YouTube dubbing can use nearby dialogue for context, recover words near window boundaries and reuse a verified voice within a scene. These changes apply to recognized non-English speech across uploads.
- With separate YouTube audio, KevFLIX can prepare up to two extra minutes of audio while you watch. The video buffer stays the same size. Fast exchanges can still outrun the dub, and uncertain lines can play in the original language.
- Short dialogue gets a second pitch check against admitted nearby voices when the initial match fails. Russian speech can stay eligible for dubbing over a background choir.
- Long English lines get a shorter wording request before voice synthesis. Local YouTube corrections can preserve reviewed English wording and distinguish dialogue from sung phrases.
- YouTube streaming can use [local Russian speech corrections](docs/YOUTUBE.md#local-russian-speech-corrections) for a specific upload and scene. The original audio, recognition transcript and timings stay intact.
- Quoted marriage proposals stay together with the speaker who reports them during translation.
- Russian dubbing protects who likes whom and common marriage proposals during shortening. It can keep the original performance for phonetic French dialogue and brief sung phrases surrounded by singing.
- A missed short line can use the speaker detector’s boundaries for a second voice match. The usual voice similarity and clean reference requirements still apply.
- When the streaming speaker detector starts, KevFLIX skips the separate offline detector warmup. The offline fallback remains available.
- KevFLIX checks the opening soundtrack while it prepares the English dub. When checked audio covers the expected wait and the encoder is keeping up, playback can start with two playable five-second pieces. A short quiet opening can still require a longer wait.
- YouTube video selection now gives the stream resolver 15 seconds. Content that requires account verification still needs a different upload.
- Russian dubbing aims for plain spoken English that fits the available time. A rushed line can get a shorter translation before another voice take. Short lines can leave a pause. The actor beta limits speedup to 22% and raises dubbed dialogue by 2 dB within the existing 4 dB total lift limit.
- Plex can start during a verified speech-free opening while the first dialogue is prepared. With the default actor dubbing settings, the player normally starts with two playable five-second segments. If speech starts immediately, playback waits for the first prepared audio.
- [YouTube](docs/YOUTUBE.md) reads supported videos in bounded ranges so playback can begin before the whole video arrives.
- The TV library loads posters as you browse. This release also improves Russian-to-English dialogue handling and adds [AV1 capability checks and optional shared E1 voice rendering](docs/AV1-AND-VOX.md).

Previous timing checks used simulated dubbed audio. The new E1 service and playback on a physical Samsung TV still need verification.

KevFLIX keeps the original files intact and uses the PC for source decoding, audio processing, scaling and encoding. A NAS can supply the source files. The TV receives a local-network HLS stream and decodes that final stream for display. The standard Plex installation is not modified.

## Included

- TizenBrew application module and an unsigned standalone Tizen launcher.
- LAN-only media delivery, one-use TV pairing codes and revocable device tokens.
- Plex libraries in the TV's left sidebar, source selection for Plex or local folders, genre/year/collection filters, sorting, and a right-side letter index.
- Title-only poster labels, watched/progress overlays, movie information, cast/crew and Plex resume positions. Video playback is the current scope; other library types can be browsed.
- Original audio selection, text subtitles, optional Plex progress synchronization and playback controls.
- On-demand source-language detection, translation to English, speaker assignments, speech separation and local speech generation.
- A single combined audio/video stream for dubbing. Playback buffers while the next segment is processed; instantaneous or sustained real-time performance is **not established**.
- Output ceiling up to **3840×2160**, optional Lanczos upscaling, NVIDIA encoding, software-encoding option, and HDR/SDR controls.
- Optional Sem watch-along context and a staged integration recipe, without replacing Sem's existing voice.
- A Windows installer, PC control panel, visible TV pairing codes, Plex sign-in, private settings and startup with Windows enabled by default.
- Automatic desktop downloads from GitHub releases, installed on the next KevFLIX start; TV-interface updates applied between viewing sessions. Existing configuration and models are preserved.

## Installation paths

### Windows PC

Download **KevFLIX-Setup-0.4.106.exe** from [Releases](https://github.com/malov-dot/kevflix/releases). This unsigned development installer supplies the control panel and a private Python runtime. It starts in setup-only mode. Use PC settings to connect Plex, add folders, install video/dubbing components and generate the TV pairing code. Tools and models download separately; setup does not play media or run inference. See [installation](docs/INSTALL.md).

### TizenBrew GitHub module

Add this GitHub module:

    malov-dot/kevflix

This is the normal TizenBrew application-module route. TizenBrew fetches the module through its public CDN, so launching through this route can require internet access. Movies, dubbing audio and viewing context still stay on the LAN.

### Offline launch after installation

Download the unsigned WGT from the latest [development release](https://github.com/malov-dot/kevflix/releases) and use TizenBrew Installer or your normal Tizen signing/install workflow. The package needs the certificate/signature appropriate for the TV; this repository does not include signing credentials or a pre-signed package.

The standalone launcher contains its own interface and connects directly to the PC worker. After initial installation and model provisioning, playback does not require internet. Optional GitHub update checks can be disabled; a network failure retains the installed interface.

See [installation](docs/INSTALL.md), [architecture](docs/ARCHITECTURE.md), [updates](docs/UPDATES.md) and [validation boundaries](docs/VALIDATION.md).

## Privacy

This repository contains reusable source and generic installation files only. It does not include private configuration, credentials, movie filenames or metadata, network details, models, personal recordings, Sem profiles, logs or private recovery material. Keep relay-config.json, private-activation/, state/, models/ and setup-records/ out of version control.

## Dependencies and licensing

See [THIRD-PARTY.md](THIRD-PARTY.md) for model/runtime provenance. Upstream names and licenses remain unchanged. Models download separately. The Windows installer bundles a pinned Python runtime and its notices. A license for new KevFLIX source has not been selected; package metadata uses UNLICENSED.
