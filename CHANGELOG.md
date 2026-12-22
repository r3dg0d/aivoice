# Changelog

All notable changes are documented here. Format: Keep a Changelog; versions: SemVer.

## [Unreleased]

## [0.1.0] - 2026-12-22

First release.

### Added
- Local text to speech with Fish Audio Drama 3 through an official llama.cpp build on a private
  UNIX socket; long text, up to 16 speakers, consistent voices, 16/24-bit WAV.
- `aivoice runtime install` (pinned llama.cpp), `aivoice models` (labelled search, licence
  checks, memory estimate, resumable verified downloads, explicit active model) and the
  `cloning-decoder` Nix app, which builds the decoder needed for cloning from the official weights.
- Voice profiles with a recorded consent basis, microphone recording, quality checks, private
  storage, export and import.
- Narration studio: takes, selective regeneration, direction, loudness (BS.1770) and true-peak
  limiting, WAV/FLAC, SRT/WebVTT; background jobs.
- Local speech recognition (Parakeet): `aivoice asr`, `aivoice narrate check`.
- Experimental `aivoice live`: speak, and Drama 3 repeats the words into a virtual microphone.
- `aivoice doctor`, `aivoice benchmark`, `aivoice devices`.
- An RVC model library (find, inspect, store). There is no RVC conversion engine.

### Added earlier: RVC model library
- Model discovery on Hugging Face (official API, `rvc` tag): search with
  language, licence and architecture-hint filters, pagination, licence-only
  view; repository details with every file's size and SHA-256, sample audio.
- Install from Hugging Face (pinned to the inspected revision, SHA-256
  verified), from a direct https link, or from a local file; ZIP archives.
- Safe model handling: `.pth` checkpoints are read by a restricted unpickler
  that cannot run code (no PyTorch involved), in a separate process with
  memory/CPU/file limits and no network; stored as safetensors.
- Compatibility inspector: RVC v1/v2, pitch or not, sample rate, hop size,
  speakers, training vs inference checkpoints, index dimension checks; never
  trusts file names or labels.
- Local library with provenance (provider, revision, hashes, licence),
  favourites and deletion; `--json` on every command.
- Project skeleton: package, CLI entry point (`aivoice --version`), tests, CI, Nix flake.
