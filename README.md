# aivoice

Local voice studio for Linux: RVC voice conversion and Fish Audio Drama 3 text to speech, with safe model management, PipeWire routing, CUDA inference and a Quickshell UI.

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

## Local text to speech: Fish Audio Drama 3 (`drama3-local`)

Optional, fully local TTS and zero-shot voice cloning with
[Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) on your own
NVIDIA GPU, through an official [llama.cpp](https://github.com/ggml-org/llama.cpp)
release (no PyTorch, no Docker, no hosted API).

```sh
aivoice drama3 status                       # runtime, weights, cloning support, server
aivoice tts --script chapter.txt -o chapter.wav --seed 42
aivoice tts --text "Hello." -o hi.wav --ref me.wav --ref-text "exact transcript" --consent
aivoice drama3 start   # keep the model loaded between calls (otherwise each call loads it)
aivoice drama3 stop
```

Models are managed with `aivoice models`:

```sh
aivoice models search                         # labelled: official / llama.cpp / community
aivoice models info ggml-org/drama-3-GGUF     # quants, sizes, licence, cloning, VRAM/RAM estimate
aivoice models download ggml-org/drama-3-GGUF --quant Q4_K_M --yes --use
aivoice models import mmproj-enc.gguf --name drama3-codec-encoder --source-repo fishaudio/drama-3
aivoice models use ggml-org --mmproj-package local--drama3-codec-encoder
aivoice models list | verify | unload | remove <package> --yes
```

- **Who published it** is shown on every result: `official` (Fish Audio),
  `llama.cpp` (ggml-org, the llama.cpp maintainers' own conversion) or
  `community`. Community uploads need `--allow-community` to download.
- **Licences are checked against the base model.** A quantisation or
  fine-tune of `fishaudio/drama-3` stays under the Fish Audio Community
  License, so a repository declaring Apache-2.0 or MIT is flagged as a
  licence conflict.
- **Before downloading:** sizes, SHA-256, whether an mmproj can clone (read
  from its GGUF header with a small Range request), and a memory estimate
  for your GPU (how much of the model stays on the GPU and how many MoE
  experts go to RAM).
- **Downloads** are pinned to a revision, verified by SHA-256, resumable
  (Ctrl-C keeps the partial file; run the command again), and checked
  against free disk space. Only GGUF data files are downloaded, never code.
- **The active model is explicit.** If its files disappear, aivoice reports
  it rather than substituting another model; `models use` stops a running
  server that still has other weights loaded.

Voice profiles keep a prepared reference, its exact transcript and a
consent record, so a voice can be reused without repeating the clip:

```sh
aivoice voices passages                      # texts to read aloud
aivoice voices record "My voice" --passage 0 --consent self
aivoice voices create "Narrator" --audio clip.wav --transcript-file clip.txt --consent self
aivoice voices check --audio clip.wav        # quality check, saves nothing
aivoice voices preview "My voice" --play
aivoice voices use "My voice"                # default narrator for `aivoice tts`
aivoice tts --script story.txt -o story.wav --voice "1=Narrator"   # voice per speaker
aivoice voices export "My voice" -o my-voice.zip   |   import   |   delete --yes
```

- **Consent is recorded** with every profile: `self` (your own voice),
  `permission` (the speaker agreed; `--consent-note` says who and how) or
  `synthetic` (a generated voice that belongs to no one). Imports need a
  fresh confirmation; the history is kept.
- **Private by default:** profiles live in `~/.local/share/aivoice/voices`
  (0700, files 0600) and never leave the machine unless you export them.
- **Reference checks:** only leading/trailing silence is trimmed (the
  transcript stays exact), loudness is normalised, and short, long, noisy,
  clipped or low-rate clips get a warning. 3-30 s is accepted; 8-12 s is
  recommended. Measured on the 4090: each second of reference adds about
  0.35 s before the first audio (1.9 s at 2.8 s, 4.4 s at 10 s), and the 10 s
  reference gave the closest clone.

- **Private server.** `llama-server` listens only on a UNIX socket in a
  0700 runtime directory (no TCP port), runs with `--offline` and no web UI,
  and aivoice only ever stops the exact process it started (PID, kernel start
  time and command line are checked).
- **Long text** is split into whole-sentence segments (the model shares 4096
  positions between prompt and audio) and a new segment starts at every
  `<|speaker:N|>` change. Inline tags such as `[whispers]` pass through.
- **Consistent voices.** A speaker tag alone does not keep the same voice
  across separate requests, so each speaker's first take becomes its voice
  reference for later segments (`--no-anchor` turns this off).
- **Cloning** needs the transcript of the reference and `--consent`
  (your own voice, or a voice whose owner agreed). It also needs an mmproj
  that contains the codec encoder; the ggml-org mmproj is decoder-only, so
  convert one from the official weights with llama.cpp's
  `convert_hf_to_gguf.py --mmproj` (`aivoice drama3 status` shows whether
  cloning is available).
- **Programmatic use:** `aivoice --json tts ... --progress` prints one JSON
  result on stdout (segments, timings, model, build) and progress events on
  stderr; `aivoice.drama3.backend.speak()` is the Python entry point.

Measured on an RTX 4090 with the Q4_K_M GGUF (experts partly in RAM via
`--fit`, about 7 GB of VRAM already used by the desktop): about 54 frames/s,
RTF about 0.5 without a reference, warm time to first audio 0.8 s
(4.3 s with a 10 s reference), peak VRAM about 22 GB of 24 GB, model load 4-9 s.

Drama 3 is licensed under the **Fish Audio Community License v1.0**:
commercial use is allowed while your annual revenue is under USD 500,000;
display "Built with Fish Audio"; no imitation of identifiable people without
consent; outputs must not be used to train other speech models; offering it
as a hosted TTS service needs a separate licence. The weights are not part of
this repository.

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
