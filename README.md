<p align="center"><img src="docs/logo.svg" width="112" alt="Garlic LLM logo: a garlic bulb on a blue square"></p>

# Garlic LLM

**Language models of 9 and 27 billion parameters running on a PS4. Offline.**

Garlic LLM is a homebrew app for the PlayStation 4. It runs [Qwen3.5-9B](https://huggingface.co/Qwen) or [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) on the console's own GPU, with no PC and no internet while it runs. It also listens, and the 9B talks and runs the Python it writes.

[Website](https://garlicllm.dev) · [Download](#install) · [Demo video](https://garlicllm.dev/#demo) · [Support the project](#support)

> **Version 1.22.** A second, larger model: Ternary Bonsai 2.5 27B, which reasons better than the 9B, in a package of its own or in one with both models. The 9B now reads up to 65K tokens and makes fewer mistakes on knowledge questions, at the same speed. Also: a switch for the PS4 Pro mode in Settings. [Download it](#install) and tell me how it went in an [issue](https://github.com/leonardo-alegria/garlic-llm/issues). This page describes 1.22, and what is new in 1.21 or 1.22 says so.

![Garlic LLM answering a question on a PS4](docs/chat.png)

## What it does

| Feature | Details |
|---|---|
| **Text chat** | Qwen3.5-9B at up to 41 tokens/s, and up to 49 tokens/s on code. 65K-token context since 1.22 (32K on a console without the [second block of memory](#how-it-works)). |
| **Bigger model** | New in 1.22: Ternary Bonsai 2.5 27B, with ternary weights, at up to 17 tokens/s and with a 32K-token context. When it thinks, it solves more math and code problems than the 9B. It listens (dictation), but it does not talk or run Python. |
| **Voice conversation** | Speak and it answers aloud (Chatterbox) in English, Spanish, Portuguese, Russian, Italian, French and German. Version 1.21 adds Arabic and Japanese. The 9B only. |
| **Dictation** | Hold a button and talk instead of typing. It understands 25 European languages (Parakeet TDT 0.6B v3). Version 1.21 adds Arabic, Japanese, Korean, Chinese, Turkish and Vietnamese (Nemotron 3.5 ASR), when the console or Settings is set to one of them. |
| **Interface** | It follows the console's language: English, Spanish, Portuguese or Russian. Version 1.21 adds French, German, Arabic, Japanese, Simplified Chinese, Traditional Chinese and Korean, and lets you choose another one in Settings. |
| **Settings** | New in 1.21 (OPTIONS): the interface's language and the dictation's, 16 colour themes, the instructions the model reads first, how long it thinks, the API and its key, and the log as a QR code. In 1.22 also the model (in the package with both) and the PS4 Pro mode. |
| **Web chat** | New in 1.21: open the console's address in your phone's browser and chat with Garlic there. Settings shows a QR code that opens it. |
| **Python mode** | Ask for a program. It writes MicroPython and the console runs it. The 9B only. |
| **Think mode** | The model reasons before it answers. Off by default; a thought takes about half a minute. |

Everything runs on the console. Nothing is sent anywhere.

Speeds were measured on a base/Slim PS4. On a PS4 Pro, chat runs at up to 45 tokens/s. Version 1.21 runs in the Pro's native mode, which uses its full GPU, and reaches up to 60 tokens/s. In voice mode the chat model runs at about 22 tokens/s, because the voice model takes the memory that speculative decoding uses. On a PS4 Pro the 27B runs whole too, with its MTP head and a 32K context, at about 20 tokens/s.

## Fork Optimizations & PS4 Pro Benchmarks

This fork adds prefill, speculative decode, caching, and API optimizations tuned for a **PS4 Pro (Neo, 36 CUs)** running **Ornith-1.5-9B** and **Ternary Bonsai 2.5 27B** (including Home Assistant voice/tool workloads and app-only `--ornith --dual` PKG builds):

- **9B prefill & speculative decode:** 2D tiled SWAR GEMM (`swar_gemm16` / `swar_gemm32_s2/s4`) with startup `swar_tune`, fused `gnorm_q8` prefill, 4-way DeltaNet verify sharding (`delta_rows_vs4`), 65,535 resident GPU embedding rows (`32,768 + 32,767`), and Neo speculative decoding (`K = 3, theta = 0.35` default; `K` up to `5` configurable via `/data/garlic_spec.txt`).
- **27B prefill & decode:** System-prompt pinning (`pin_buf`), 32K CPU `ROW_CACHE`, 36-CU Neo split tuning, batched `k_qk_tq` & fused norm/silu/sig kernels, 8-token `TERN_MVN`, DeltaNet decode sharding, and per-shape decode tuning.
- **API & conversation caching:** Non-blocking background `conv_disk` writer (idle-debounced, abortable, 0 ms request stall), CPU tokenized system+tools prefix cache, and multi-tool incremental KV reuse.
- **Native 9B Vision (PS4 GPU, 0 MiB permanent GPU RAM):** On-demand 27-block Qwen3.5/Ornith-1.5-9B ViT + 2×2 merger streamed (`2x` double-buffered) from `/data/ornith_dual_models/qwen3.5-9b-vis.bin` (`470.3 MiB`, q8i) through 6 zero-spill GCN kernels (`shaders/vision.cl`) with M-RoPE (`chat/mrope.h`) and OpenAI `/v1/chat/completions` `image_url` support (`data:image/jpeg|png|gif|bmp;base64,...`, up to 8 MiB body). Leaves 64K context, 65,535 embedding rows, and text/HA speeds completely untouched.

### Measured Speedup vs OG Garlic LLM (PS4 Pro)

| Workload | OG 9B | Fork 9B | 9B Speedup | OG 27B | Fork 27B | 27B Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Cold HA Turn 1 (974 tok)** | 7.59 s | **5.29 s** eng (`5.67 s` TTFT) | **1.43×** eng (**1.34×** TTFT) | 17.05 s | **16.90 s** (`16.2 s` eng) | **1.01–1.05×** |
| **Warm HA Turn 1 (Pin, 18 new)** | 0.51 s | **0.16 s** eng (**0.48 s** TTFT) | **3.19×** eng (**1.06×** TTFT) | 17.05 s | **1.08 s** (`0.39 s` eng) | **15.8×** |
| **HA Turn 2 (699 new tok)** | 4.84 s | **3.78 s** eng (**3.91 s** TTFT) | **1.28×** eng (**1.24×** TTFT) | 12.17 s | **11.51 s** (`11.4 s` eng) | **1.06×** |
| **Interleaved follow-up (52 new)** | 0.47 s | **0.33 s** eng (`0.68 s` TTFT, `0 ms` disk) | **1.42×** eng | 17.54 s | **3.57 s** (`0.93 s` eng) | **4.9×** (**18.9×** eng) |
| **Long prompt (2,846 tok)** | 19.28 s | **15.03 s** cold / **1.41 s** bg-disk hit | **1.28×** cold (**13.7×** disk hit) | 48.89 s | **46.25 s** (`46.1 s` eng) | **1.06×** |
| **Decode (HA / code / prose)** | ~42–55 tok/s | **63.2–64.7** HA · **59.5** code · **41.5** prose | **~1.25–1.35×** | ~22–24 tok/s | **25.5–33.4 tok/s** | **1.15–1.40×** |
| **Native 9B Vision (`256×256` / real-world photo)** | N/A | **1.60 s** ViT (`2.84 s` TTFT) · **2.53–2.70 s** ViT (`180–189` vis tok, `36–64 tok/s`) | **New** (`0 MiB` perm GPU) | N/A | Text-only | — |

**9B Vision setup:** Generate `qwen3.5-9b-vis.bin` (`python3 pc/convert_vision.py --repo Ornith-AI/Ornith-1.5-9B --out qwen3.5-9b-vis.bin`), upload it via FTP to `/data/ornith_dual_models/qwen3.5-9b-vis.bin`, and send OpenAI `image_url` data URLs to `/v1/chat/completions`.

## Requirements

- A PS4, PS4 Slim or PS4 Pro running [GoldHEN](https://github.com/GoldHEN/GoldHEN). It works on firmware 9.00, 9.04, 11.00, 11.52, 12.02, 12.50, 13.50, 13.52, 14.00 and 14.02.
- About 6 GB of free space for the 9B, 7 GB for the 27B or 12 GB for the package with both, or twice as much if you copy the package to the console's own disk before installing it.
- To use your voice: any ordinary microphone the console recognises.
- To type on a real keyboard: any USB keyboard. Press OPTIONS in the on-screen keyboard (✕) to open the console's keyboard.

Other firmware versions are not tested yet. If you try one, please [open an issue](https://github.com/leonardo-alegria/garlic-llm/issues) with the result.

## Install

1. Download one of the 1.22 packages, with the models inside, from [garlicllm.dev](https://garlicllm.dev/download/) or [Hugging Face](https://huggingface.co/garlic-llm/garlic-llm-ps4):
   - **Garlic LLM 9B** (about 6.0 GB): faster, with voice and Python.
   - **Garlic LLM 27B** (about 6.8 GB): reasons better, more slowly. It installs as an app of its own, next to the 9B.
   - **Garlic LLM**, with both models (about 12.1 GB): one app with the 9B and the 27B, and *Settings → Model* switches between them. It takes the place of Garlic LLM 9B.
2. Copy the PKG to the console and install it like any other homebrew package (*Settings → Debug Settings → Game → Package Installer*).
3. Open **Garlic LLM 9B**, **Garlic LLM 27B** or, with both models, **Garlic LLM** from the home screen. The first screen loads the model; after that it needs no PC and no connection. The package with both models asks which one to start the first time.

**Updating.** Download the new package and install it over the old one. The models are inside, so there is nothing else to copy. To go back to an earlier version, install its package again.

## Controls

**Chat**

| Button | Action |
|---|---|
| ✕ | Type a message |
| OPTIONS | [Settings](#settings) (1.19 and 1.20: the console's keyboard) |
| □ (hold) | Dictate a message; release to finish |
| ○ | Stop the answer |
| △ | New chat |
| ↑ ↓ or left stick | Scroll |
| L1 | Voice mode (the 9B) |
| R1 | Run the Python program in the last answer (the 9B) |
| R3 or touchpad | Think mode on / off |
| L3 | [API](#api) on / off |
| L2 / R2 | Temperature down / up |

After dictating, choose what to do with the text: ✕ send, △ edit, □ record again, ○ discard.

**Keyboard**

| Button | Action |
|---|---|
| ✕ | Type the selected key |
| □ | Delete (hold to repeat) |
| △ | Space |
| L1 | Shift |
| R1 | Emoji |
| L2 (hold) | Dictate and add the text |
| R2 | Send |
| ○ | Close |
| OPTIONS | The console's own keyboard (a USB keyboard; in 1.21 also Chinese, Japanese and Korean input); its text is added |

**Voice mode:** hold □ to talk (this also interrupts the answer), △ starts a new chat, ○ leaves voice mode.

The interface follows the console's language. In 1.21, Arabic and Persian text reads right to left, and the on-screen keyboard has a layout for each interface language except Chinese; for Chinese, press OPTIONS on the keyboard to use the console's own keyboard.

## Settings

> New in version 1.21.

Press **OPTIONS** on the chat screen. ✕ opens or changes, ○ goes back, OPTIONS closes Settings.

- **Model** (1.22, in the package with both models). The 9B or the 27B. The app restarts with the one you choose and opens it from then on.
- **App.** The interface's language and the dictation's, apart: each starts on *Automatic*, which follows the console (dictation follows the interface). A new dictation language takes effect the next time you open the app. The colour theme: the same 16 as Garlic Imagine's, or *Custom* with a colour of your own. On a PS4 Pro, *PS4 Pro mode* (1.22, on by default): on, the app uses the Pro's whole GPU; off, as much of it as a standard PS4 has. It takes effect the next time you open the app.
- **Conversation.** The instructions the model reads before each conversation: Garlic's, your own (edit them with the keyboard) or none. *Reset to Garlic's* brings them back. Changes apply from the next new conversation. How long think mode may reason: 512, 1024 or 4096 tokens; the API uses the same limit.
- **API and web chat.** Whether the API is on when Garlic opens (L3 turns it on and off at any time), its key, and a QR code that opens the web chat on a phone.
- **Report and log.** The log as a QR code: a phone photo of the TV is enough to send it. [`pc/read_report.py`](pc/read_report.py) turns the photo back into the log.
- **Controls.** What each button does.

The choices are kept in `/data/garlic_settings.txt` and your own instructions in `/data/garlic_prompt.txt`.

## How it works

A PS4 gives homebrew no compute API and no machine-learning library, so Garlic LLM talks to the GPU directly.

- **Compute kernels.** The model's operations (matrix products over 4-bit weights, attention, normalisation) are OpenCL C kernels compiled by LLVM for the console's GCN architecture. They are in [`shaders/`](shaders/).
- **Hand-written command buffers.** The app dispatches those kernels by writing PM4 packets itself, the low-level commands a graphics driver would normally generate.
- **Speculative decoding.** Qwen3.5's own MTP head drafts up to two tokens ahead, and the full model verifies them in one pass.
- **Custom Q4 and Q3 weights.** The 9B is stored in two formats made for these kernels. Q4 holds 4-bit weights and is used for most matrices and the output head. Q3 holds 3-bit weights (about 3.5 bits each with their scales) and is used for the two largest matrices of each layer, the MLP's gate and up projections. Storing everything in Q4 would take about 384 MiB more, which the console does not have free. Since 1.22 these weights are tuned against the original model, which wins back about two thirds of what rounding them had cost on a knowledge test in 16 languages ([`CREDITS.md`](CREDITS.md#techniques) says how).
- **Ternary weights.** Each of the 27B's weights is −1, 0 or +1, times a scale shared by its group, as its authors trained it. The app keeps those values as they are and runs them with kernels written for them.
- **4-bit attention cache.** The attention cache is quantized to 4 bits too, which is how a 65K context fits.
- **A second block of memory** (1.22). The packages also ask the console for a second block of 512 MiB of memory the GPU can use. With it the 9B reads up to 65K tokens, and the 27B runs whole, with its MTP head and a 32K context. On a console that does not give it, the 9B reads up to 32K tokens and the 27B runs reduced: one of its 64 layers left out, an 8K context, no dictation and no MTP head.
- **All of the console's memory.** The app declares its memory to the system, which gives it the 128 MiB that apps built the way this one is otherwise lose.
- **GPU-visible memory.** The weights live in "Garlic" memory, the PS4's name for the memory the GPU reads directly. That is where the project's name comes from.
- **The rest is plain C.** The tokenizer, the user interface, the text renderer and the audio path run on the CPU. Python programs run on an embedded [MicroPython](https://micropython.org).

The app is built with the open-source [OpenOrbis](https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain) toolchain. The techniques, the measurements and the dead ends are written up in a 165-page guide, [*27 Billion Parameters on a PS4*](https://ko-fi.com/s/5d8050b149).

## API

Garlic LLM can serve an OpenAI-compatible API on your network, so that your own programs and apps use the model on the console. It is off until you turn it on.

> The API came with the test version 1.20. Version 1.21 added tools, reasoning, `context_length`, the usage in streams, `/health`'s busy state and requests of up to 1 MiB, and 1.22 the 27B, the 9B's 64K context and the switch between models.

**Turn it on.** On the chat screen, press **L3** (click the left stick). The top of the screen then shows where the API listens, for example `API · 192.168.1.5:8080`. L3 again turns it off. To have it on every time Garlic opens, turn on *Settings → API and web chat → Turn on when Garlic opens* (until 1.20, L3 itself was remembered).

**Web chat** (1.21). Open the same address in a browser on your network, for example `http://192.168.1.5:8080`, and a chat page opens. *Settings → API and web chat → Open on your phone* shows a QR code with that link (and the key, if there is one).

**Use it.** Point any OpenAI client at that address, with `http://192.168.1.5:8080/v1` as its base URL:

```bash
curl http://192.168.1.5:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

- `GET /v1/models`, `POST /v1/chat/completions` (`stream: true` for server-sent events), `GET /health`. `GET /` is the web chat and `GET /garlic/ui` its colours and language.
- The context window is 65536 tokens with the 9B and 32768 with the 27B (32768 and 8192 on a console without the second block of memory). `GET /v1/models` reports it as `context_length`, so clients can size what they send. The messages, the tools' definitions and the reply share it, and `usage.prompt_tokens` counts the tools too. Without `max_tokens` the reply may use the rest of the window, so a long answer or a long tool call is not cut short. A request that does not fit gets `400` with the code `context_length_exceeded` and the numbers. A long prompt takes a while to read: on a base PS4 the 9B reads 30K tokens in about 8 minutes and 60K in about 23.
- `GET /health` also says whether a request sent now would wait, for clients that can send it elsewhere: `{"status":"ok","busy":false,"waiting":0}`. `busy` is `true` while a request is being answered or the console itself uses the model (a chat reply, the keyboard, voice mode, dictation, a Python program); `waiting` counts the requests in line. It needs no API key.
- The OpenAPI 3.1 description is at `GET /openapi.json` (also in [`chat/assets/openapi.json`](chat/assets/openapi.json)). It needs no API key.
- Replies are generated the way the chat generates its own, speculative decoding included.
- One request runs at a time, and the chat screen is busy while it does: it says that a request is being answered, and ○ stops the reply (the client gets what was written so far, with `finish_reason: "length"`). Requests wait while the keyboard, voice mode or a Python program is open. Chat requests sent meanwhile wait their turn, up to 8 in all (more get `503` with the code `busy` and `Retry-After: 5`); `/v1/models` and `/health` answer at once.
- A client may stop a reply at any time, for example with a stop button, by closing the connection or by being killed (a reset connection): the console ends that reply and keeps running.
- A request is a conversation of its own, so the one on the console's screen is cleared.
- In the package with both models, `GET /v1/models` lists both, and `loaded` says which one is running. A request that names the other one (its name, or any name with `9b` or `27b` in it) gets `503` with the code `model_loading` and a `Retry-After`: the app restarts with that model and turns the API back on by itself, after about a minute for the 27B and a minute and a half for the 9B.
- A conversation is read once. Clients send the whole conversation with every message; the console keeps what it already read of the last one, so a new message only reads what is new. Using the chat, dictation, voice mode or a Python program on the console in between makes the next request read it all again.
- Reasoning follows the console's think mode (R3 or the touch pad). A request can choose for itself: end the last message with `/think` or `/no_think`, or send `"chat_template_kwargs": {"enable_thinking": true}` (or `false`). The reasoning comes back apart from the answer, as `reasoning_content`, so chat apps that show reasoning put it in their thinking box. It takes up to 1024 tokens, the same as on the console (*Settings → Conversation* sets 512, 1024 or 4096), and `max_tokens` counts the answer only.
- Tools (function calling) work as with OpenAI: send `tools`, and the model answers with `tool_calls` and `finish_reason: "tool_calls"`; send the results back as `role: "tool"` messages. `tool_choice` takes `auto`, `none`, `required` or one of the functions in `tools`, and `parallel_tool_calls: false` keeps one call per reply. A streamed reply sends its text as usual and each call whole at the end.
- Agent apps work as they do with other servers: the whole conversation with every request, many tools with their JSON schemas, `developer` messages (read as `system`), assistant turns of calls without content. A request may be up to 1 MiB, with up to 65536 JSON values.
- With `"stream_options": {"include_usage": true}` a stream ends with one more chunk before `data: [DONE]`: no choices, the usage of the whole reply.
- In a whole reply or that last usage chunk, `usage.prompt_tokens_details.cached_tokens` counts prompt tokens reused from a saved prefix (zero when none were reused). They still count toward `usage.prompt_tokens`. When there are reasoning tokens, `usage.completion_tokens_details.reasoning_tokens` counts them separately; they still count toward `usage.completion_tokens`.
- A request the console cannot take says why: the body is not valid JSON, has no body, is not an object or has too many values (`400`, code `invalid_body`); it does not fit the context window (`400`, code `context_length_exceeded`); it is over 1 MiB (`413`). The console's log has each refusal too.
- Web pages can call the API from a browser: every answer allows any origin (CORS).
- Only `n = 1` is supported; `logprobs`, `logit_bias` and similar parameters are ignored.
- For an API key, turn on *Require a key* in *Settings → API and web chat*, which makes one and shows it (or put your own in `/data/garlic_api_key.txt`). Requests then need `Authorization: Bearer <key>`. Without a key, anyone on your network can use the API while it is on, and clients that insist on a key accept any text.
- The API passes your messages to the model as they are: it does not add Garlic's instructions.
- If the screen shows `API · :8080`, the app could not read the console's address: it is in *Settings → Network → View Connection Status*.
- To try a client without a console, [`tests/api_host/`](tests/api_host/) builds a server for Windows with this same API and a stand-in model that greets, calls tools and reads their results back. The first lines of its `server.c` say how to build and run it.

## Use another model

> New in version 1.21. The 27B's, in 1.22.

Garlic LLM can start another model instead of the built-in one: a fine-tune that keeps the built-in model's shapes and tokenizer, such as a coding model or an abliterated one. The 9B app takes another Qwen3.5-9B, and the 27B app another Ternary Bonsai 2.5 27B. Other architectures and bigger models do not run.

**Convert a 9B.** On a PC with this repository, for a model on Hugging Face (`<model>` is the part of its name after the slash):

```bash
python pc/checkpoint.py <owner>/<model>
python -m modal run pc/modal_qwen35_9b.py::convert --src <owner>/<model>
modal volume get garlic-hf-cache out/<model>-mix.bin models/
modal volume get garlic-hf-cache out/<model>-mix.json models/
python pc/convert_9b_q4s.py --mix=models/<model>-mix.bin --out=models/<model>
```

- The first command checks the model against Qwen3.5-9B: its configuration and the name and shape of every tensor. A model that does not match stops there, with a list of what differs.
- The second runs on Modal, like the first conversion of the built-in model (see [Build from source](#build-from-source)).
- The last writes `models/<model>/`, the folder for the console.

**Convert a 27B.** The model must be a GGUF in the built-in model's ternary format (PTQ1_0), with the same tensors and shapes. On a PC with this repository:

```bash
python pc/variant_27b.py --gguf=<GGUF path or URL> --check
python pc/variant_27b.py --gguf=<GGUF path or URL> --base=<bonsai-2.5-27b-t1.bin> --out=models/<model>
```

- The first command reads only the GGUF's header and says whether the model fits.
- The second writes `models/<model>/`. It takes every weight from the GGUF and lays it out as the built-in file does. `--base` is the built-in weights file, as a path or a URL: about 90 MiB of it is read (the token order, the scale tables and the MTP head). A URL for `--gguf` is read in parts while it converts, so the GGUF never has to be on the disk. `--cache=DIR` keeps what was read.
- The new model uses the built-in MTP head. The head only drafts tokens and the model checks each one, so the answers are the new model's own. The further its weights are from the built-in ones, the fewer drafts it accepts and the slower chat runs.

**Copy it to the console.** Start GoldHEN's FTP server, set `PS4_IP` to the console's address and run:

```bash
python pc/upload_model.py --model models/<model>
```

It checks the folder and copies it to `/data/garlic/models/<model>/`. A folder copied by hand works the same. Its name has at most 32 bytes.

- A 9B's folder holds `qwen3.5-9b-q4s.bin`, and can also hold `model.idx`, `qwen3.5-9b-mtp.bin` and `mtp.idx`. It takes 4.32 GiB on the console, or 4.52 GiB with its own MTP head.
- A 27B's folder holds `bonsai-2.5-27b-t1.bin` and `model.idx`. It takes 5.64 GiB on the console.

**Choose it.** When the models folder holds a model, the app shows a list before it loads: the built-in model first, then the folders. ↑ ↓ choose and ✕ starts. The app remembers the choice and opens the list on it the next time. With no model in the folder, the app starts as before. The 9B app lists the 9B folders, and the 27B app the 27B folders.

- It works with the all-in-one package and with a plain build.
- The header and the API show the folder's name as the model's name.
- A 9B folder without its own `qwen3.5-9b-mtp.bin` uses the built-in MTP head. That head was trained on Qwen3.5-9B's own weights: the further a model's weights are from them, the fewer drafted tokens it accepts and the slower chat runs. `convert_9b_q4s.py` converts the model's own MTP head when its checkpoint has one.
- Before it loads a folder, the app checks its files against the built-in model. If they do not match (another conversion, or a file copied halfway), it names the file and starts the built-in model.

## Build from source

You only need this to change the app. The build scripts are written for Windows.

**Tools**

- Python 3 with `numpy` and `Pillow`.
- The [OpenOrbis PS4 Toolchain](https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain) in `toolchain/OpenOrbis/PS4Toolchain/`.
- [Zig](https://ziglang.org) in `toolchain/zig/`. Its bundled clang compiles both the C code and the GCN kernels.
- The .NET runtime in `toolchain/dotnet/`, for OpenOrbis' package tool.

To keep the tools somewhere else, set the `GARLIC_TOOLCHAIN` environment variable to that folder.

**Build the app**

```bash
python build_chat.py
```

This writes the PKG to `build/chat/`. Add `--27b` for the 27B app, or `--dual` for the package with both models. Add `--upload` to also copy the package to the console over FTP. For `--upload`, set the `PS4_IP` environment variable to your console's address and start GoldHEN's FTP server.

A build from source is the same as the packages: [`chat/ext_mem_ps4.c`](chat/ext_mem_ps4.c) asks the console for the [second block of memory](#how-it-works), through the two functions described in [`chat/ext_mem.h`](chat/ext_mem.h).

The app's data files (fonts, tokenizer tables, compiled kernels) are already in `chat/assets*`, so a build does not need the scripts in `pc/`.

**Model files**

A plain build keeps the weights outside the package. The app looks for each of these files first inside its package (`/app0/models`) and then in `/data` on the console:

| File | Size | Contents |
|---|---|---|
| `qwen3.5-9b-q4s.bin` | 4.32 GiB | Qwen3.5-9B |
| `qwen3.5-9b-mtp.bin` | 0.20 GiB | The MTP head for speculative decoding |
| `parakeet-v3-q4i.bin` | 0.33 GiB | Speech to text in the European languages |
| `nemotron-3.5-asr-q4i.bin` | 0.33 GiB | Speech to text in Arabic, Japanese, Korean, Chinese, Turkish and Vietnamese |
| `chatterbox-t3.bin` | 0.29 GiB | Text to speech, first stage |
| `chatterbox-s3gen-mf.bin` | 0.09 GiB | Text to speech, second stage |
| `bonsai-2.5-27b-t1.bin` | 5.64 GiB | Ternary Bonsai 2.5 27B and its MTP head (the 27B app, which also uses the two speech-to-text files) |

The code can also build a smaller app with Qwen3.5-4B (`--4b`, weights in `qwen3.5-4b-q4i.bin`). It has no speculative decoding and is not released as a package.

Download them from [Hugging Face](https://huggingface.co/garlic-llm/garlic-llm-ps4). `python pc/upload_model.py <file>` copies a file to `/data` on the console. To build the all-in-one package instead, put the files in `models/` and add `--full` to the build command.

The scripts that made them from the original checkpoints are in `pc/`, and each one's header describes its inputs and the file format it writes. The first conversion of the Qwen models (`pc/modal_qwen35*.py`) runs on [Modal](https://modal.com), on machines with 32 to 64 GB of memory.

**Repository layout**

| Path | Contents |
|---|---|
| `chat/` | The app: engine, user interface, tokenizer, voice, Python runner |
| `chat/py/` | MicroPython and its port to the console |
| `shaders/` | The GPU kernels |
| `pc/` | Converters for the models, reference implementations in NumPy, and the scripts that build the app's data files |
| `build_chat.py` | Builds the PKG |

## Troubleshooting

- **"Couldn't start".** A model file is missing or incomplete. Install the package again. With a build from source, check the files in `/data` against the table above.
- **"This model can't be used"** (1.21). The chosen folder in `/data/garlic/models` does not match the built-in model, and the app started the built-in one. Convert the model again and copy it with `python pc/upload_model.py --model`, which checks the folder first.
- **The 27B shows an 8K context and does not take dictation** (1.22). The console did not give the [second block of memory](#how-it-works) when the app started, so the 27B runs reduced; the 9B reads up to 32K tokens in that case. Each start asks for the block again: close the app and open it again.
- **Error CE-34878-0 when you close the 27B** (1.22). It shows on a PS4 Pro with firmware 9.00, after the app has closed, and nothing is lost. The 9B closes cleanly on those consoles, and so does the 27B on Pros with other firmwares.
- **Dictation hears nothing.** Check that the console sees your microphone, and keep □ held while you speak.
- **Dictation writes the wrong language.** It follows the console's language. To dictate in Arabic, Japanese, Korean, Chinese, Turkish or Vietnamese, set the console to that language (*Settings → Language*) and open the app again.
- **Anything else.** The app writes a log to `/data/ps4ai_log.txt`. Attach it when you [open an issue](https://github.com/leonardo-alegria/garlic-llm/issues).

## Questions

**Does it need internet?** No. The model, the voices and the speech recognition run on the console.

**Which model should I choose?** The 9B is faster, talks and runs Python. The 27B is slower and reasons better, above all on math and code. The package with both lets you switch in Settings.

**Does it run on a PS4 Pro?** Yes. Version 1.19 runs at up to 45 tokens/s, as if the Pro were a base PS4. Version 1.21 runs in the Pro's native mode, which uses its full GPU, and reaches up to 60 tokens/s; in 1.22, *PS4 Pro mode* in Settings can leave half of the GPU unused, as on a standard PS4. The 27B runs on a Pro too, at about 20 tokens/s; on firmware 9.00, closing it shows an error ([Troubleshooting](#troubleshooting)).

**And on a PS5?** No. Garlic LLM is written for the PS4's GPU and system software.

**Can it harm my console?** It is an ordinary homebrew app and contains no exploit. It needs GoldHEN, which you install at your own risk.

**Is this the first AI on a PS4's GPU?** As far as I know, yes. I found no earlier public project that runs a language model on the PS4's GPU. If you know of one, please [open an issue](https://github.com/leonardo-alegria/garlic-llm/issues).

## Support

Garlic LLM is free and open source. If you want to see more of it (more consoles tested, faster kernels), you can help fund the work:

- [PayPal](https://www.paypal.com/donate/?business=leonardoalegria2002%40gmail.com&currency_code=USD)
- [Ko-fi](https://ko-fi.com/leonardoalegria)
- Buy the guide, [*27 Billion Parameters on a PS4*](https://ko-fi.com/s/5d8050b149) (PDF, pay what you want from 19 USD)

Bug reports and test results from other consoles help just as much.

## Licence and credits

The app's code is licensed under the [GNU General Public License v3.0](LICENSE). The models and third-party components keep their own licences:

| Component | Author | Licence |
|---|---|---|
| Qwen3.5-9B and Qwen3.5-4B | Alibaba Qwen | Apache-2.0 |
| Ternary Bonsai 2.5 27B | Prism ML (built from Qwen3.8-27B, Alibaba Cloud) | Apache-2.0 |
| Chatterbox (text to speech) | Resemble AI | MIT |
| Voices for Russian, Arabic and Japanese | Mozilla Common Voice contributors | CC0-1.0 |
| Japanese kanji readings (pykakasi's dictionary, from KAKASI and UniDic) | Hiroshi Miura and contributors, the KAKASI authors | GPL-3.0-or-later |
| Parakeet TDT 0.6B v3 (speech to text) | NVIDIA | CC-BY-4.0 |
| Nemotron 3.5 ASR (speech to text) | NVIDIA | OpenMDW-1.1 |
| MicroPython | The MicroPython project | MIT |
| Twemoji | Twitter, Inc. and other contributors | CC-BY-4.0 |
| Fonts: Selawik, Noto (including Noto Sans Arabic, SC, TC, JP and KR), Arimo, Inconsolata, Cascadia Mono | Their authors | SIL OFL 1.1 |
| DejaVu Sans | Its authors | Bitstream Vera licence and public domain |

The complete notices are in [`CREDITS.md`](CREDITS.md) and ship inside the app.

Garlic LLM is built with the [OpenOrbis PS4 Toolchain](https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain) and runs on consoles with [GoldHEN](https://github.com/GoldHEN/GoldHEN). Both are third-party projects by their own authors, and Garlic LLM would not exist without them.

## Contact

Garlic LLM is built by [Leonardo Alegría](https://www.linkedin.com/in/leonardoalegria/). Questions, collaborations and press: [leo@garlicllm.dev](mailto:leo@garlicllm.dev). Bugs and test results go to [GitHub issues](https://github.com/leonardo-alegria/garlic-llm/issues).

---

Not affiliated with or endorsed by Sony Interactive Entertainment. PlayStation and PS4 are trademarks of their owners.
