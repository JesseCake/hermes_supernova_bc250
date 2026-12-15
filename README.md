# A home AI assistant on an AMD BC-250

How I run a household voice and chat assistant on cheap second-hand hardware. The brains are a 35B
model on an AMD BC-250 board; the assistant is [Hermes Agent](https://github.com/NousResearch/hermes-agent)
on a small machine next to it; the house talks to it through smart speakers, Telegram and the desktop
app. Nothing goes to the cloud.

This is a write-up of one working setup, not an installer. Each section says what I did and **why**,
so you can adapt it to your own hardware. The odd-looking settings are all explained.

## Contents

- [The setup at a glance](#the-setup-at-a-glance)
- [The BC-250](#the-bc-250)
- [The model and llama.cpp](#the-model-and-llamacpp)
- [Serving it: llama-swap, or llama-server on its own](#serving-it-llama-swap-or-llama-server-on-its-own)
- [Hermes on a second machine](#hermes-on-a-second-machine)
- [Slots: why two, and who uses which](#slots-why-two-and-who-uses-which)
- [The prompt cache: why it matters most](#the-prompt-cache-why-it-matters-most)
- [The plugins](#the-plugins)
- [Numbers](#numbers)
- [Things I tried that didn't pay off](#things-i-tried-that-didnt-pay-off)
- [Troubleshooting](#troubleshooting)

## The setup at a glance

```
 speakers (ESP32 / Pi)          phone (Telegram)        desktop app
          \                          |                      /
           \                         |                     /
        ┌───────────────────────────────────────────────────────┐
        │  Hermes Agent gateway  (Jetson Orin NX, 16 GB)         │
        │  speech-to-text (Parakeet), text-to-speech (Piper),    │
        │  plugins: speakers, memory, prompt cache, lists, ...   │
        └───────────────────────────────────────────────────────┘
                                   │  OpenAI-style API over the LAN
                                   ▼
        ┌───────────────────────────────────────────────────────┐
        │  AMD BC-250  (16 GB shared memory, Vulkan)             │
        │  llama-swap :8080  →  llama-server "qwen4-q2"          │
        │  Qwen4-35B-A3B, 2-bit, MTP drafting, 2 slots x 80K     │
        └───────────────────────────────────────────────────────┘
```

| Part | What | Why |
| --- | --- | --- |
| Model server | AMD BC-250 | 16 GB of fast GDDR6 shared memory and an RDNA2 GPU, cheaply, second-hand |
| Assistant | Hermes Agent on a Jetson Orin NX | Any small Linux box will do. Hermes itself is light; the Jetson also runs speech-to-text |
| Model | [Qwen4-35B-A3B, Unsloth `UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | A mixture-of-experts model: 35B parameters of knowledge, but only ~3B used per token, so it's fast |
| Serving | llama.cpp's `llama-server` (Vulkan) behind [llama-swap](https://github.com/mostlygeek/llama-swap) | llama.cpp runs on the BC-250's GPU through Vulkan; llama-swap lets other models share the board |
| Speakers and phone | ESP32 and Raspberry Pi speakers, and the house phone through Asterisk | See [the intercom plugin](#the-plugins) |

Splitting the two jobs over two machines means the BC-250 gives all of its memory to the model, and
the assistant, its databases and speech processing never compete with it.

## The BC-250

The BC-250 is a board AMD made for crypto mining, built around a cut-down PlayStation 5 APU (codename
Cyan Skillfish, `gfx1013`): 6 Zen 2 cores (12 threads), an RDNA2 GPU, and 16 GB of GDDR6 shared by
both. They turn up cheaply second-hand. It needs its own power supply and good airflow: it's a bare
board made for a rack.

GDDR6 is the point. Generating text is limited by how fast the weights can be read from memory, and
graphics memory is several times faster than the DDR in a typical mini PC.

### Making the most of it

I run Ubuntu 26.04 (kernel 7.0) with Mesa's RADV Vulkan driver. On top of that, from the BC-250
community:

| Tool | What it does here |
| --- | --- |
| [bc250_memcfg](https://github.com/fanoush/bc250_memcfg) | Sets the firmware's fixed VRAM carve-out to the minimum, 512 MB (`UMA_SIZE 512`). The GPU doesn't need it: it maps ordinary system memory instead (below), so every other megabyte stays usable by both |
| [bc250-cu-live-manager](https://github.com/WinnieLV/bc250-cu-live-manager) | Turns on all 40 of the GPU's compute units (24 are enabled from the factory) and reapplies that at boot. See also [bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock), which explains the registers and measured about 1.6x faster prompt processing |
| [cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor) | Adjusts the GPU clock with load (the stock firmware doesn't). I cap it at 1850 MHz: past that it runs hot for little gain |

### Kernel parameters: letting the GPU use (almost) all the memory

```
amdgpu.gttsize=14750 ttm.pages_limit=3959290 ttm.page_pool_size=3959290
```

Linux sees about 14.35 GiB of the 16 GB (the rest is the 512 MB carve-out and firmware). By default
the GPU may only map half of system memory, which would cap the model at about 7 GB. These raise the
limit: `amdgpu.gttsize` (in MiB) is how much the GPU may map, and the two `ttm` settings (in 4 KiB
pages, about 15 GB) let the memory manager hand that much over. Add them to `GRUB_CMDLINE_LINUX_DEFAULT`
in `/etc/default/grub`, run `sudo update-grub` and reboot.

I also keep a 4 GB swap file, as a cushion rather than something that should be used.

## The model and llama.cpp

### Why a 2-bit 35B model rather than a 4-bit small one

On 16 GB the choice is roughly a 9-14B model at 4 bits or a 30B+ mixture-of-experts model at 2-3
bits. For an assistant that has to call tools reliably, follow long instructions and keep track of a
conversation, the large model at low precision behaves noticeably better than the small one at high
precision. Unsloth's "dynamic" quants (`UD-`) keep the most sensitive layers at higher precision,
which is what makes 2-bit usable at all.

Because only ~3B parameters are active per token, it also generates as fast as a small dense model:
65-90 tokens a second here.

### Building llama.cpp

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12
```

I'm on build `b13185`. Multi-token prediction (below) needs a recent one.

### Getting the model

The model is [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), quant
`UD-IQ2_XXS` (two files, about 23 GB). The 8-bit vision projector is from
[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF):

```bash
pip install -U huggingface_hub   # provides the hf command
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ2_XXS/*" --local-dir ~/models/qwen4
hf download ggml-org/Qwen4-35B-A3B-GGUF mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir ~/models/qwen4
mv ~/models/qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf ~/models/qwen4/mmproj-Q8_0.gguf
mkdir -p ~/llama-slots          # where saved slots go (see --slot-save-path)
```

### The server command, explained

This is the command llama-swap runs ([llama-swap.yaml](llama-swap.yaml)); run on its own, it gets
`--host 0.0.0.0 --port 8080` instead of `--port ${PORT}` ([below](#option-b-llama-server-on-its-own)):

```
llama-server --port ${PORT} -lv 1 --alias qwen4-q2
  -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  -ngl 99 -fa on
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
  -c 163840 --parallel 2 -ctk q4_0 -ctv q4_0
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
  --mmproj mmproj-Q8_0.gguf
  --cache-ram 0 --slot-save-path /home/you/llama-slots
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0
  --spec-draft-n-ubatch 128 --spec-draft-sampling probabilistic --spec-draft-n-max 2
```

| Setting | Why |
| --- | --- |
| `-ngl 99 -fa on` | Every layer on the GPU; flash attention, which uses less memory for long contexts |
| `-ot per_layer_token_embd=CPU` | **The trick that makes it fit.** This model has a per-layer token embedding table of about 11.5 GB (the second GGUF file is mostly that). It's a lookup table, not maths: each token only needs its own rows. Kept on the CPU side, it's never copied into GPU memory |
| `--load-mode mmap --lazy-mode on` | The table is read from the SSD as it's needed rather than loaded up front, and Linux keeps the rows in use in its page cache. In normal use this reads 5-10 MB/s from disk. It needs an SSD, and it needs free memory for the page cache: when memory runs short, reads jump to hundreds of MB/s and everything crawls (see [Troubleshooting](#troubleshooting)) |
| `-c 163840 --parallel 2` | Two slots of 80K tokens each ([why two](#slots-why-two-and-who-uses-which)). The total context is split evenly between the slots |
| `-ctk q4_0 -ctv q4_0` | The KV cache (the model's working memory for a conversation) at 4 bits. This model only keeps a KV cache in 10 of its 41 layers (the rest are a recurrent kind), so at 4 bits a token costs about 6 KB, and 160K tokens fit in about 1 GB. I haven't noticed a quality cost |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | The model's recommended sampling. Hermes doesn't send its own, so these apply |
| `--mmproj mmproj-Q8_0.gguf` | The vision part, so the agents can look at photos. The 8-bit version (from `ggml-org`) instead of the 16-bit one saves about 300 MB, which this setup needs |
| `--cache-ram 0` | Turns off llama-server's own prompt cache in system RAM. Memory is too tight for it, and the [prompt cache plugin](#the-prompt-cache-why-it-matters-most) does the job from the SSD instead |
| `--slot-save-path` | Where slots can be saved to and loaded from. The prompt cache plugin needs this |
| `--spec-type draft-mtp` | **Multi-token prediction.** The model has a small extra layer trained to guess the next couple of tokens; the main model checks the guesses in one go, and every correct guess is a token for free. About 30% faster for lists and code, a little for chat |
| `-ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 128` | The drafter's own KV cache at 4 bits and a small batch. At the defaults its buffers didn't fit and the server failed to start |
| `--spec-draft-sampling probabilistic --spec-draft-n-max 2` | Guess at most 2 tokens, sampled the way the main model samples. With greedy guesses and temperature 1.0, chat was 10% *slower* than without MTP: too many guesses were thrown away |
| `-lv 1` | Log errors only. llama-server is very chatty by default |
| `--alias qwen4-q2` | The name `/v1/models` reports. Hermes matches it to find the context size ([below](#hermes-on-a-second-machine)) |

### Where the memory goes

| | |
| --- | --- |
| Model weights on the GPU (the first GGUF file) | ~12 GB |
| KV cache, 2 x 80K at 4 bits, plus the drafter's | about 1 GB |
| Vision projector (8-bit) | ~0.6 GB |
| Compute buffers | the rest |
| Free for the page cache (the embedding table) | ~500 MB after loading |

That last line is the one to watch. Bigger context, the 16-bit vision projector or an f16 drafter
cache each ate it and sent the disk reads through the roof.

## Serving it: llama-swap, or llama-server on its own

Two ways to run the model server. Both work with everything else in this guide.

- **Option A, llama-swap** (what I use): one address for several models. The assistant's model stays
  loaded, and when something else asks for another model, a coding model for an agent in your IDE
  say, llama-swap swaps it in, then back on the next Hermes request.
- **Option B, llama-server on its own**: simpler, one model, nothing in between. Choose this if the
  board only ever serves Hermes.

### Option A: llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) is a small proxy: it listens on port 8080 and
starts the right llama-server for whichever model a request names.

1. Download the Linux amd64 archive from its
   [releases page](https://github.com/mostlygeek/llama-swap/releases) and install the binary:

   ```bash
   tar xzf llama-swap_*linux_amd64*.tar.gz llama-swap
   sudo install llama-swap /usr/local/bin/
   ```

2. Copy [llama-swap.yaml](llama-swap.yaml) to your home folder, change `/home/you` to your own home,
   and check it:

   ```bash
   llama-swap -config ~/llama-swap.yaml -validate
   ```

3. Run it as a service, `/etc/systemd/system/llama-swap.service`:

   ```ini
   [Unit]
   Description=llama-swap model proxy
   After=network.target

   [Service]
   Type=simple
   User=you
   ExecStart=/usr/local/bin/llama-swap --config /home/you/llama-swap.yaml --listen :8080
   Restart=on-failure
   RestartSec=5

   [Install]
   WantedBy=multi-user.target
   ```

   ```bash
   sudo systemctl daemon-reload && sudo systemctl enable --now llama-swap
   curl -s localhost:8080/running     # qwen4-q2, "ready", about 20 s after starting
   ```

What the config does:

- `qwen4-q2` has **no `ttl`**, so it never unloads for being idle, and a **startup hook preloads it**,
  so it's ready at boot.
- It's also the **`default`** alias, for clients that don't name a model.
- It's in an **exclusive group**: 16 GB holds one of these models at a time. Add other models (the
  config has a commented coding-model example) to the same group. A request for one unloads
  `qwen4-q2`; the next Hermes request brings it back, which takes about 20 s. Give the others a `ttl`
  so they don't sit there once you've finished with them.
- **Logging is errors only**: `logLevel: error` for llama-swap, `-lv 1` for llama-server. Both are
  very chatty otherwise.

#### The one oddity: Hermes talks to `/upstream/qwen4-q2`

llama-swap routes the OpenAI endpoints by model name, but not llama-server's `/slots` endpoint, which
the prompt cache plugin uses to save and load slots. So Hermes is pointed at llama-swap's direct path
to the model, where every endpoint passes straight through:

```
http://bc250.lan:8080/upstream/qwen4-q2/v1
```

Anything else (your IDE's coding agent, a chat UI) uses the normal address, `http://bc250.lan:8080/v1`,
and names its model.

### Option B: llama-server on its own

Run the same command directly, listening on the network, as a service,
`/etc/systemd/system/llama-server.service`:

```ini
[Unit]
Description=llama-server (qwen4-q2)
After=network.target

[Service]
Type=simple
User=you
WorkingDirectory=/home/you
ExecStart=/home/you/llama.cpp/build/bin/llama-server --host 0.0.0.0 --port 8080 -lv 1 --alias qwen4-q2 \
  -m /home/you/models/qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -ngl 99 -fa on --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -c 163840 --parallel 2 -ctk q4_0 -ctv q4_0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --mmproj /home/you/models/qwen4/mmproj-Q8_0.gguf \
  --cache-ram 0 --slot-save-path /home/you/llama-slots \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 \
  --spec-draft-n-ubatch 128 --spec-draft-sampling probabilistic --spec-draft-n-max 2
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now llama-server
curl -s localhost:8080/health      # {"status":"ok"} once it's loaded
```

Hermes then uses the plain address, `http://bc250.lan:8080/v1`.

## Hermes on a second machine

Hermes runs on a Jetson Orin NX, but nothing here needs a Jetson: any always-on Linux machine with
a few GB of RAM works. Install Hermes as its docs say, then point each profile (agent) at the BC-250
as a custom provider. With llama-swap (option A):

```yaml
model:
  default: qwen4-q2
  provider: "custom:bc250-chat"

custom_providers:
  - name: bc250-chat
    base_url: http://bc250.lan:8080/upstream/qwen4-q2/v1
    model: qwen4-q2
    api_mode: chat_completions
    extra_body: {id_slot: 0, cache_prompt: true}
```

With llama-server on its own (option B), the `base_url` is `http://bc250.lan:8080/v1`; everything
else is the same.

Hermes finds the context size by asking `/v1/models` for the model by name, which is why the server
has `--alias qwen4-q2`. Without it, Hermes guesses (131K here, wrong) and compresses conversations too
late. If you rename things, Hermes caches the model list in `~/.hermes/cache/endpoint_model_metadata.json`:
delete the stale entries.

I run three profiles: `default` (me, on Telegram and the desktop app), one for my partner, and
`voice` for the speakers. The voice profile has `agent: reasoning_effort: none`: thinking out loud
before answering adds seconds of silence that a voice conversation can't afford.

## Slots: why two, and who uses which

A slot is one conversation's place in llama-server, with its own KV cache. A slot that's asked to
serve a different conversation has to throw its cache away and read the new prompt from the start.
A Hermes prompt is big: the system prompt, the tools and skills come to 12-20K tokens before anyone
says anything, and at ~550 tokens a second that's **20-40 seconds** to read.

So the two slots are split by who's talking:

| Slot | Who talks on it |
| --- | --- |
| 0 | The chats: Telegram and the desktop app, for both people |
| 1 | The speakers |

The speakers get a slot to themselves so they're always ready: nobody waits 30 s after saying the
wake word.

### Where background jobs go

Hermes also runs small jobs alongside a conversation: titling a chat, compressing a long one, the
memory plugin learning from what was said, the gym tracker's filing helper. Each of those is sent to
the *other* slot from the conversation it's working for:

- the chats' background jobs run on slot 1;
- the speakers' background jobs run on slot 0.

Otherwise a job would land on its own conversation's slot and knock it out while the conversation was
still going. The cost is that the other slot gets bumped now and then; the prompt cache plugin puts
that slot's own start back about 20 seconds after it goes quiet.

This is set per task under `auxiliary:` in each profile:

```yaml
# in the chat profiles (their conversations use slot 0)
auxiliary:
  title_generation:
    extra_body: {id_slot: 1}
  compression:
    extra_body: {id_slot: 1}
  # ... and so on for each task

# in the voice profile (its conversations use slot 1), the same tasks get id_slot: 0
```

Two slots of 80K each, rather than three or four smaller ones, because a slot is only worth having if
its prompt stays put, and 80K leaves plenty of room above a 20K start for a long chat.

## The prompt cache: why it matters most

Two slots still aren't enough on their own: two people chatting share slot 0, background jobs pass
through slot 1, and every switch would mean another 20-40 s read. The
[llama-cache plugin](https://github.com/JesseCake/hermes_llama_cache) fixes that:

- **It makes the prompt start byte-identical every time.** Hermes puts changing details (the date,
  for one) inside the system prompt, which defeats any cache; the plugin moves them out of the way.
- **It saves each agent's start to the BC-250's SSD** once (a 450-525 MB file), and loads it back
  into the slot in about **1 second** whenever another agent or job has used the slot since. 20-40
  seconds becomes 1.
- **It keeps slots primed.** When something else has used a slot and it's been quiet for 20 seconds,
  it loads the slot's own agent back, so the next conversation finds it ready. The speakers also ask
  for this on every hang-up.
- **It saves a long conversation before another agent takes its slot**, and loads it back when it
  carries on.
- It recognises when llama-server's setup changes (context size, model, drafting) and forgets the
  saved files that no longer fit, and it leaves llama-swap alone when another model is loaded.

It's the single biggest difference to how this setup feels.

## The plugins

All are standalone Hermes plugins; each one's README explains how to install it.

| Plugin | What it adds | How it helps on modest hardware |
| --- | --- | --- |
| [llama-cache](https://github.com/JesseCake/hermes_llama_cache) | The prompt cache above | Turns 20-40 s waits into about 1 s |
| [Supernova intercom](https://github.com/JesseCake/hermes_supernova_intercom) | Smart speakers and phone lines as a Hermes platform: wake word or pick up the phone, speech in and out, who's speaking, announcements (it can ring you), hanging up, and talking over it to interrupt | Fast speech-to-text (NVIDIA Parakeet, about 0.1 s on the CPU) and sentence-by-sentence speech (Piper), so replies start talking before they're finished. Keeps the voice slot primed after each call |
| [supernova-memory](https://github.com/JesseCake/hermes_supernova_memory) | Long-term memory per person plus a shared household one; recalls what's relevant before each reply, learns on its own | Recalls only what's relevant instead of stuffing every memory into the prompt, which would make the start change and grow |
| [Named lists](https://github.com/JesseCake/hermes_named_lists) | Shopping lists and the like, personal or shared between agents | Small, exact tools: a 2-bit model is reliable with them |
| [Recipes](https://github.com/JesseCake/hermes_recipes) | A household recipe book | |
| [Gym tracker](https://github.com/JesseCake/hermes_gym_tracker) | An exercise log per person: "75 kg on chest flys" | Hard decisions (which exercise is this?) go to a small helper call on the background slot, so the conversation's slot isn't disturbed |
| [PTV trains](https://github.com/JesseCake/hermes_ptv_melbourne) | Melbourne train times, written to be read aloud | |

The speakers themselves:

| Speaker | Hardware |
| --- | --- |
| [supernova_satellite_linux](https://github.com/JesseCake/supernova_satellite_linux) | A Raspberry Pi or any Linux box with a microphone and speaker; wake word. Ours uses a reSpeaker XVF3800 for echo cancellation (below) |
| [supernova-satellite-m5atomecho](https://github.com/JesseCake/supernova-satellite-m5atomecho) | M5Stack Atom Echo; press the button to talk |
| [supernova-kincony-idf](https://github.com/JesseCake/supernova-kincony-idf) | KinCony board, ESP-IDF firmware |

A phone works too: an analogue phone on an ATA (ours is a Grandstream HT802) registers with Asterisk
on the Jetson, and picking it up goes straight to the agent. The agent can ring it as well, to read
out a reminder. Phones cancel their own line echo, so you can talk over the agent there too.

These grew out of [Supernova](https://github.com/JesseCake/supernova), the home-grown voice assistant
they replace.

### Talking over it, like a person

The best upgrade for a speaker is a microphone with **echo cancellation**. Ours is a Seeed
[reSpeaker XVF3800 USB 4-Mic Array](https://wiki.seeedstudio.com/respeaker_xvf3800_introduction/)
on a Raspberry Pi. The speaker plays through the array too, so the chip knows exactly what it's
playing and removes it from what the mics hear. What's left is the room, and you.

That means the speaker can keep listening while it talks, so you can just cut in, the way you would
with a person:

- "...and the forecast for tomorrow is a high of twen-" "No, I meant Saturday." It stops within a
  fraction of a second, and what you said becomes your next message. You don't have to repeat
  yourself or wait for the wake word.
- The agent is told it was interrupted (`[Interrupted your reply to say:]` in front of your
  words), so it answers what you said instead of carrying on with the old reply.
- It works over the greeting, if you start talking straight after the wake word, and over the
  goodbye: talking over "You're welcome!" keeps the conversation open.

It's stricter than normal listening (0.3 s of clear speech), so a cough or a clatter in the kitchen
doesn't stop it. To turn it on, set `echo_cancelling: true` in the speaker's `config.yaml`; the
speaker tells the plugin when it connects. Speakers without echo cancellation would hear their own
voice and interrupt themselves, so they leave it off and stop with a button instead.

## Numbers

Measured on this setup (generation speed in tokens a second, from a short prompt):

| | Chat (temp 1.0) | A list | Code |
| --- | --- | --- | --- |
| Without multi-token prediction | 64 | 64 | 64 |
| With it (the settings above) | 67-73 | 84-87 | 89-92 |

| | |
| --- | --- |
| Reading a prompt | ~550 tokens/s (13.9K tokens in 25 s) |
| Loading a saved start from the SSD | 1.0-1.3 s for 11-21K tokens |
| Saving a start | 2-2.5 s, 450-525 MB |
| Loading the model (llama-swap start) | ~20 s |
| Speech-to-text (Parakeet, on the Jetson's CPU) | ~0.1 s for a spoken command |

## Things I tried that didn't pay off

- **A bigger context.** 96K per slot fit, but left too little memory for the embedding table's page
  cache: disk reads went from a few MB/s to hundreds and generation slowed to a crawl. 80K is the
  balance.
- **A unified KV cache** (`--kv-unified`), letting either slot use whatever the other doesn't. It
  worked, but cost about 400 MB more memory than the split version whatever the per-slot cap, and
  tripled the disk reads. Not worth it at this size.
- **Greedy MTP drafting with 3 guesses.** Faster for code, slower for chat at temperature 1.0. Two
  probabilistic guesses is better all round.
- **Smaller KV formats** ("TurboQuant" and friends) need forks of llama.cpp; mainline's `q4_0` was
  enough.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Everything suddenly crawls, and `vmstat 2` shows `bi` (disk reads) in the hundreds of MB/s | Memory too tight for the embedding table's page cache. Drop the context, use the 8-bit vision projector, or check for something else using RAM |
| llama-server fails to start with a Vulkan allocation error | A buffer didn't fit; usually the drafter's (`-ctkd`/`-ctvd q4_0`, `--spec-draft-n-ubatch 128`) or too much context |
| The GPU only has ~7 GB | The kernel parameters above aren't applied: `cat /proc/cmdline` |
| Slow, and the GPU shows 24 CUs | The CU layout isn't being restored at boot: check `bc250-cu-live-manager.service` |
| The first message after a quiet spell takes 20-40 s | The start isn't saved or was changed (a skill or tool edit): `hermes llama-cache status` |
| Hermes reports the wrong context size | `--alias` missing, or a stale entry in `~/.hermes/cache/endpoint_model_metadata.json` |
| The cache plugin says it's off | With llama-swap, Hermes isn't using the `/upstream/qwen4-q2` address; or `--slot-save-path` is missing |
