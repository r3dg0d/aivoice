# aivoice

Local RVC voice conversion studio for Linux: safe model management, PipeWire routing, CUDA inference, Quickshell UI.

Local voice conversion for Linux built around **RVC v2**, for creative,
consented and disclosed synthetic audio.

## Status

**Early development — not usable yet.** Only the package skeleton exists
today (`aivoice --version`). Planned work:

- RVC v2 inference engine (CUDA, measured optimisations) with offline and
  real-time conversion
- Model manager that treats downloaded weights as untrusted (no pickle
  loading in the main process, hash checks, size limits, safe extraction)
- Model discovery via official APIs or user-provided links, respecting
  licences, rate limits and access restrictions
- PipeWire/WirePlumber virtual microphone with clean teardown, push-to-talk,
  privacy mute, feedback-loop protection
- Measured latency and performance reporting, Quickshell studio UI, Nix package

## Use policy

For your own voice, original or fictional voices, and voices you have
explicit permission to use. This project will not include features for
impersonating real people, bypassing voice authentication, or deceptive
calling.

## Development

```bash
nix develop
pytest
ruff check .
mypy src
```

## License

MIT — see [LICENSE](LICENSE).
