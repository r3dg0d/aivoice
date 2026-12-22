# aivoice

Local text to speech for Linux with **Fish Audio Drama 3**: voice cloning with recorded
consent, a narration studio, and an experimental live voice. Everything runs on your own
NVIDIA GPU; there is no account, API key or cloud service. *Built with Fish Audio.*

## Get started

You need Linux, an NVIDIA GPU with 24 GB of VRAM (about 17 GB free), 32 GB of RAM and 30 GB of
disk (10 GB more while building the cloning decoder). Measured on an RTX 4090; smaller cards have not been tested.

```sh
nix profile install github:r3dg0d/aivoice/v0.1.0        # or: pip install "aivoice[asr] @ git+https://github.com/r3dg0d/aivoice@v0.1.0"
aivoice runtime install --yes                           # official llama.cpp build, 679 MB
aivoice models download ggml-org/drama-3-GGUF --yes --use   # 23.5 GB, resumable
aivoice tts --text "Hello from my own computer." -o hello.wav
```

For voice cloning, saved voices and narration, also build the decoder that can clone. It is
converted from Fish Audio's own weights (9.9 GB download, removed afterwards):

```sh
nix run github:r3dg0d/aivoice/v0.1.0#cloning-decoder -- --yes
aivoice asr install --yes        # optional: word check and live voice, 674 MB
aivoice doctor                   # what is ready and what is missing
aivoice benchmark                # speed and memory on your machine
```

The AI Voice Studio panel for Quickshell/iNiR is in
[privsec-tools](https://github.com/r3dg0d/privsec-tools).

Every command accepts `--json`. Exit codes: 0 ok, 1 error, 2 usage,
3 refused (needs `--yes` or `--consent`, unsafe or incompatible),
4 provider or network error, 130 cancelled.

## Text to speech

Fully local TTS and zero-shot voice cloning with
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

### Narration studio

```sh
aivoice narrate new "Chapter 1" --script ch1.txt --voice "1=Mira" --speaker-name 0=Narrator --seed 7
aivoice jobs submit -- narrate render "Chapter 1"     # long renders in the background
aivoice jobs status <id>   |   jobs wait <id>   |   jobs cancel <id>
aivoice narrate show "Chapter 1"                     # segments: ready / ~stale / !missing
aivoice narrate regen "Chapter 1" 12 --direction "quietly, with dread"
aivoice narrate edit "Chapter 1" 7 --text "New line [sighs] here."  # then: narrate render
aivoice narrate select "Chapter 1" 12 1              # go back to an earlier take
aivoice narrate anchor "Chapter 1" --speaker 0 --segment 3   # re-cast a voice from a take
aivoice narrate export "Chapter 1" -o ch1.flac --lufs -16 --true-peak -1 --srt ch1.srt --vtt ch1.vtt
```

- **Takes are kept.** Every render of a segment is a take; one is selected.
  Only what changed is rendered again: a take is stale when its text,
  direction, speaker or voice changed since it was made.
- **Consistent voices across sessions:** a speaker uses its voice profile,
  or else its first take becomes the speaker's anchor (re-cast it from any
  take with `narrate anchor`). Shorter anchors start faster (about 0.35 s of
  waiting per second of anchor); 8-12 s is a good length.
- **Direction** uses the forms documented in the Drama 3 technical report:
  point tags (`[sighs]`, `[laughs]`, `[pause]`, `[clears throat]` ... where
  the event should happen), scoped tags (`<whisper>...</whisper>`,
  `<slow>`, `<emphasis>`), and a per-segment `--direction` applied as a style
  prefix. The wording is free natural language. Measured on the 4090: a
  "raising his voice" direction made a line 11.6 dB louder and raised its
  pitch from 223 to 319 Hz; a `<whisper>` span came out unvoiced. Relative
  notes ("happier versus previous") need earlier takes in context, which the
  llama.cpp runtime does not support, so aivoice refuses them.
- **Mastering:** loudness to a target (ITU-R BS.1770 / EBU R128 integrated
  loudness; -16 LUFS by default, -14 for YouTube, -23 for broadcast) and a
  look-ahead true-peak limiter (-1 dBTP by default). Measurements match
  ffmpeg's `ebur128` within 0.1 LU. FLAC needs `flac` or `ffmpeg`.
- **Subtitles** (SRT, WebVTT): segment boundaries are exact; cues inside a
  long segment are timed by character count (approximate). Direction tags
  are removed; `--subtitle-speakers` prefixes cues with speaker names.

### Speech recognition and checking the words

```sh
aivoice asr install --yes                    # Parakeet v3 int8 + Silero VAD, 674 MB, CPU only
aivoice narrate check "Chapter 1"            # listens to the takes, lists words that differ
aivoice asr transcribe clip.wav
```

`narrate check` transcribes each selected take and compares it with the script (spelling
variants and numbers are folded). A flagged take is one to listen to, not proof of a mistake.
Recognisers measured on the CPU (8 threads; 24 LibriSpeech clips, 20 Drama 3 sentences):

| engine | human speech WER | Drama 3 WER | median per clip |
|---|---|---|---|
| **Parakeet TDT 0.6B v3 int8** (used) | 2.2 % | 0 % | 0.12-0.2 s |
| Whisper small.en int8 | 4.2 % | 0.5 % | 1.1-1.2 s |
| Whisper large-v3-turbo int8 (5 + 8 clips) | 2.7 % | 0 % | 4.4-4.8 s |
| Moonshine base v2 (ONNX) | failed on 7 of 24 clips, all 9.9 s or longer | 0.9 % | 0.05 s |

Parakeet is CC-BY-4.0 (NVIDIA), Silero VAD MIT, sherpa-onnx Apache-2.0.

### Live voice (experimental)

```sh
aivoice devices
aivoice live --input <microphone> --voice "My voice"     # Ctrl-C stops
```

Drama 3 has no speech-to-speech mode. `aivoice live` is a cascade: when you pause, your words
are recognised and Drama 3 says them into a virtual microphone ("AI Voice microphone") that
other applications can select. Expect one to three seconds of delay, and only the *words* carry over: your
timing, emotion, laughter and accent do not. Recognition mistakes are spoken as heard.

- Measured on the 4090 from the end of speech to the first sound out: 1.1-1.4 s without a voice
  reference, 2.4-2.5 s with a 4 s one (independent recording of the virtual microphone; the
  0.5 s pause that ends an utterance is included). Each extra second of reference adds about
  0.35 s, so use a short voice for live.
- Audio is processed in memory on this computer and never saved. The microphone is released and
  the virtual devices are removed when it stops, also if it is killed.

### Using aivoice from other programs (FilmCraft and similar)

Every command takes `--json` and prints one JSON object on stdout (`kind`
names the result; errors are `aivoice.error` with a `code`), and `--progress`
prints JSON events on stderr. Exit codes: 0 ok, 1 error, 2 usage, 3 refused
or needs confirmation, 4 provider/network, 130 cancelled. Long work runs as
a job: `aivoice --json jobs submit -- narrate render P` returns an id;
`jobs status` reports progress and, when done, the command's JSON result.
Python callers can use `aivoice.drama3.backend.speak()` and
`aivoice.narration.project` directly. Everything stays on this machine.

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
  build one with `nix run github:r3dg0d/aivoice#cloning-decoder -- --yes`.
  Without Nix, run `python -m aivoice.cloning_decoder --converter <llama.cpp b13132 source>`
  in an environment with PyTorch and Transformers.
- **Programmatic use:** `aivoice --json tts ... --progress` prints one JSON
  result on stdout (segments, timings, model, build) and progress events on
  stderr; `aivoice.drama3.backend.speak()` is the Python entry point.

`aivoice benchmark` on an RTX 4090, i9-14900K, 32 GB RAM (Q4_K_M, 22 GB of VRAM free):

| | |
|---|---|
| load from disk | 24 s (4-9 s when the file is still in memory) |
| first audio, no voice / 10 s reference | 0.6 s / 3.4 s |
| speed, no voice / 10 s reference | 1.9x / 1.2x real time |
| peak VRAM / server RAM | 19 GB / 13 GB |
| wrong words (6 sentences, checked by Parakeet) | 0 |

The experts that do not fit on the GPU are read into RAM up front when enough is free;
otherwise they are memory-mapped, and the first sentences after a cold start are much slower.

Drama 3 is licensed under the **Fish Audio Community License v1.0**:
commercial use is allowed while your annual revenue is under USD 500,000;
display "Built with Fish Audio"; no imitation of identifiable people without
consent; outputs must not be used to train other speech models; offering it
as a hosted TTS service needs a separate licence. The weights are not part of
this repository.

## RVC model library

An older part of aivoice finds and stores RVC voice-conversion models. It does **not** convert
voices: there is no RVC engine in this release.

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
