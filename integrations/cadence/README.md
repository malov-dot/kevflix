# Optional Windows E1 service

This directory contains the service process and interactive client adapter for a separately provisioned Cadence E1 installation. The movie client ships in the desktop installer. The voice host, private reference files, native runtime, model, approval records and per-machine settings are external dependencies. The public installer cannot configure those on its own.

## Deployment contract

* The approved voice package supplies these three modules, a copy of [resident.py](../../relay/app_runtime/resident.py) named `owner_link.py`, the [wire protocol](../../actor-tts/runtime-adapter/cadence_wire.py), and the host modules named below. Its parent directory holds the approved voice-model manifest. The voice host must route CUDA synthesis through `voice_link.RemoteEngine` after its normal reference and role validation. Keep output, cleanup, song handling and cancellation in the host.
* The host provides `shared_cadence.SharedQ8Engine`, `capacity_for`, the movie reference validator and renderer in `cadence_movie`, and controlled delivery in `custom_speak`. The native data directory supplies the Q8 ABI bindings and checkpoint manifest. All of these must be covered by the local approval process.
* Install the on-demand Windows task `KevFLIX Cadence E1 v2` in the same interactive user account, with limited privileges, no triggers, no time limit and one simultaneous instance. Use the approved environment's pythonw with isolated mode and no bytecode writing, passing the absolute path to owner_main.py. The task keeps the worker outside both application job objects.
* Under the local application data folder, `KevFLIX/cadence/resident-v2.json` holds the absolute paths to the host configuration and approved voice manifest in `config` and `manifest`, plus its lowercase SHA-256 digest in `sha256`. Select the matching package with the host's normal approval tool while both voice workers are stopped. Never copy registration or endpoint files between machines.

## Lifetime and scheduling

A client authenticates before retaining the process. The worker loads E1 on the first valid synthesis request and keeps native calls on one thread. Interactive requests invalidate movie preparation heartbeats and cancel outstanding movie audio at a callback boundary. The two endpoints use separate current-user secrets. They share a local Windows account trust boundary. Movie clients cannot choose the interactive role on their endpoint.

The last disconnect starts a 15-second grace period. Process exit also releases the client's socket. A legacy host remains supported until the new package is selected. The service refuses to load alongside a listening legacy voice worker.
