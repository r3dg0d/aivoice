# aivoice

Local RVC voice conversion studio for Linux: safe model management, PipeWire routing, CUDA inference, Quickshell UI.

Local voice conversion for Linux built around **RVC v2**, for creative,
consented and disclosed synthetic audio.

## Status

**In development.** Model management works today; voice conversion (the RVC
inference engine, real-time PipeWire routing) is being built next.

Working now:

- **Search** RVC models on Hugging Face through its official API (the `rvc`
  tag), with language, licence and architecture-hint filters and a
  licensed-only view. `aivoice info` lists every file with its size and
  SHA-256 and any sample audio before you download anything.
- **Install** from Hugging Face (pinned to the inspected revision, SHA-256
  verified), from a direct https link you paste (for catalog sites without an
  API, such as AIVoices or voice-models.com), or from a local `.pth`/`.zip`.
- **Untrusted files stay inert.** `.pth` checkpoints are pickles, which can
  run code when opened. aivoice never opens them with PyTorch: a restricted
  reader that can only rebuild arrays converts them to safetensors in a
  separate process with memory/CPU/file limits and no network. ZIP archives
  are checked for traversal, symlinks and bombs; downloads have a size cap.
- **Compatibility inspection** from the weights themselves (not file names):
  RVC v1 or v2, pitch or not, sample rate, hop size, speaker count, training
  versus inference checkpoints, and whether an index matches the model.
- **Library** with provenance (source, revision, hashes, licence),
  favourites and deletion.

```bash
aivoice search --licensed-only
aivoice search narrator --language en --architecture v2
aivoice info OWNER/REPO
aivoice install OWNER/REPO --file path/model.pth --index path/added.index --yes --progress
aivoice import https://huggingface.co/OWNER/REPO/resolve/main/model.zip --yes
aivoice import-file ~/Downloads/voice.zip
aivoice list
aivoice inspect NAME
aivoice delete NAME --yes
```

Every command accepts `--json`. Exit codes: 0 ok, 1 error, 2 usage,
3 refused (unsafe or incompatible model, size limit, approval needed),
4 provider or network error, 130 cancelled.

Sources: Hugging Face is searched through its documented API. AIVoices has
no API and disallows automated access to `/api` in robots.txt, and
voice-models.com has no API or terms; aivoice does not scrape either, so
paste the model's download link instead. Google Drive links are refused
(they need an interactive confirmation); download in a browser and use
`import-file`.

Settings: `~/.config/aivoice/config.toml`:

```toml
[models]
max_download_mb = 1024     # per file
licensed_only = false      # hide models without a stated licence in search
# dir = "~/voice-models"
```

An optional `HF_TOKEN` in `~/.config/aivoice/secrets.env` (mode 600) raises
Hugging Face's rate limit.

Planned next: RVC v1/v2 inference on CUDA (RMVPE pitch, retrieval index,
pitch shift, protect, filter radius), offline and real-time conversion,
PipeWire virtual microphone with clean teardown, measured latency, and the
AI Voice Studio widget.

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
