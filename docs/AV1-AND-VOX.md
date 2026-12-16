# AV1 playback and shared E1 voice rendering

## AV1 playback

The default `tv.video_codec` setting is `auto`. When the player opens, let the library stay idle for the silent playback test. Settings â†’ Test this TV repeats the test. Each TV qualifies separately. The worker prefers NVENC AV1 when the required resolution and bit depth passed, the encoder is available and GPU headroom permits. HDR requires the 10-bit test. The TV may continue to use its earlier codec while the clips are being prepared.

Movies, progressive YouTube videos and live YouTube streams use fragmented MP4 with AV1 and AAC. The source file stays unchanged. Auto can also select HEVC for movies. The `av1` setting skips HEVC. Both modes retain H.264 for incompatible devices and encoder or playback failures. A failure starts a new playback generation so the player never mixes segment formats. The YouTube browsing interface is separate from video playback.

## Shared E1 voice service

Selecting the custom E1 checkpoint routes actor cloning and dialogue to the existing Cadence worker. KevFLIX never starts an E1 engine. The original movie checkpoint keeps its independent renderer. The installer retains an existing selection unless given a new one.

The worker publishes a short-lived loopback endpoint protected by Windows current-user DPAPI. Both processes must run under the same Windows account. Requests authenticate both ends before passing dialogue and verified actor WAV bytes. The worker accepts no file paths or role overrides. Only the movie renderer writes the resulting audio. Personal voice references and conversation state stay in the host.

An E1 take requires an already warm CUDA session with enough reference capacity. A request yields to incoming host speech at the next native PCM callback. A disconnected client discards partial audio. If the worker is unavailable, KevFLIX waits or retains the original audio under its usual playback policy. Other stages such as source separation and speech analysis still need their own GPU lease.

Provision only after the matching voice worker has been approved and activated. With KevFLIX stopped, use its Python runtime with `scripts/provision_vox.py --model-source "<E1 GGUF file>" --runtime-source "<existing KevFLIX native runtime folder>" --reference-in-place`. The local library files are verified for installer compatibility. They do not load the E1 model. Re-provision the original movie GGUF to return to independent voice rendering.

## Movie preparation with shared E1

E1 provisioning selects `gpu_lease.sem_mode = keystone`. The older modes still apply to independent installations. KevFLIX contacts Keystone on loopback using `gpu_lease.keystone_port` (default 8094). Library and queue probes only read status. Preparation requires an authenticated warm worker and zero running or queued Keystone requests. Activity samples cover engine work and voice requests. They cannot establish that a call has ended.

The Windows watchdog requests a short reservation from `/v1/sem/vram` while it holds the movie GPU mutex. The target in MiB includes the translation budget, `separation_mib` (default 1024 for Qwen3), at least 3072 free and the configured admission margin (default 512). A reservation alone cannot start a job. The engine and local GPU readings must both reach the target and stay there through the sampling window. The two allowed child processes are the analysis and separation workers.

The shared profile batches up to two translation rows at a time. It moves inactive Whisper weights or twelve inactive translator layers to system RAM between requests. All inference for those models remains on CUDA. Starting host speech, a missing heartbeat, engine activity, a changed reservation or sustained GPU pressure preempts the job. Keystone restores the expert pool when the 12-second reservation expires. KevFLIX renews every four seconds while needed. The API has no atomic claim or owner-conditional release. KevFLIX checks the serial and amount and avoids an unconditional reset.

## Local checks

Run `python -B -m unittest discover -s tests -v`. Set `KEVFLIX_TEST_FFMPEG` to the Windows FFmpeg executable to exercise NVIDIA encoding and a simulated TV report. For file verification set `KEVFLIX_TEST_E1` and `KEVFLIX_TEST_RUNTIME` to the model file and native runtime folder. These checks use no voice inference.
