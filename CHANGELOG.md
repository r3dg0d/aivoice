# Changelog

All notable changes are documented here. Format: Keep a Changelog; versions: SemVer.

## [Unreleased]

### Added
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
