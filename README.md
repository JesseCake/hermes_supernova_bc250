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
- [Rare wrong results: finding a GPU voltage fault](#rare-wrong-results-finding-a-gpu-voltage-fault)
- [The model and llama.cpp](#the-model-and-llamacpp)
- [Serving it: llama-swap, or llama-server on its own](#serving-it-llama-swap-or-llama-server-on-its-own)
- [Hermes on a second machine](#hermes-on-a-second-machine)
- [Slots: why three, and who uses which](#slots-why-three-and-who-uses-which)
- [The prompt cache: why it matters most](#the-prompt-cache-why-it-matters-most)
- [The plugins](#the-plugins)
- [Tuning log: squeezing out the last drop](#tuning-log-squeezing-out-the-last-drop)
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
        │  Qwen4-35B-A3B, 2-bit, MTP drafting, 3 slots, 128K     │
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
| [cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor) | Adjusts the GPU clock with load (the stock firmware doesn't). I cap it at 2000 MHz, and raised the voltage there from the default 960 mV to 1000 mV after finding [rare wrong results](#rare-wrong-results-finding-a-gpu-voltage-fault). It throttles at 85 °C, and long prompts do reach that: see [heat](#heat-is-the-next-limit) |

### Beyond language models

The same board can train image models and paint video with them, using PyTorch over Vulkan. My
[PyTorch guide](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration) covers the setup, and
[where this could go](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration#where-this-could-go):
bigger models, tighter memory, and what a second board would add. It can't share the GPU with
llama-server, though: there isn't enough memory for both, so I stop one to run the other.

### Kernel parameters: letting the GPU use (almost) all the memory

```
amdgpu.gttsize=14750 ttm.pages_limit=3959290 ttm.page_pool_size=3959290 kho=off
```

With kdump removed and `kho=off` (both [below](#getting-512-mb-back-from-the-kernel)), Linux has
15,205 MB of the 16,384 MB. By default
the GPU may only map half of system memory, which would cap the model at about 7 GB. These raise the
limit: `amdgpu.gttsize` (in MiB) is how much the GPU may map, and the two `ttm` settings (in 4 KiB
pages, about 15 GB) let the memory manager hand that much over. Add them to `GRUB_CMDLINE_LINUX_DEFAULT`
in `/etc/default/grub`, run `sudo update-grub` and reboot.

I also keep a 4 GB swap file as a cushion. It can't rescue a model that's too big: the GPU's memory is
effectively pinned, so the kernel can run out of RAM and kill llama-server with gigabytes of swap
still free. I've seen exactly that.

### Getting 512 MB back from the kernel

Ubuntu had set aside 512 MB for `kdump`, which keeps a spare kernel in reserved memory to record a
dump if the main one crashes. On this board that's worth more to the model. Check yours:

```bash
cat /sys/kernel/kexec_crash_size     # 536870912 = 512 MB reserved, 0 = none
```

**Do both of these steps before rebooting.** Doing only the first left me with *less* usable memory
than I started with, and the model wouldn't load.

1. Remove kdump. You lose the ability to capture kernel crash dumps:

   ```bash
   sudo apt purge kdump-tools linux-crashdump
   ```

2. Add `kho=off` to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then:

   ```bash
   sudo update-grub && sudo reboot
   ```

Afterwards:

```bash
cat /sys/kernel/kexec_crash_size     # 0
grep -o kho=off /proc/cmdline        # kho=off
grep CmaFree /proc/meminfo           # 0 kB
free -m                              # total: 15205
```

**Why `kho=off`?** KHO (Kexec Handover) lets a kernel pass memory to the next one across a kexec, and
it's on by default in this Ubuntu kernel. It tries to reserve scratch memory at boot. While kdump held
its 512 MB, that attempt failed and KHO switched itself off
(`KHO: Failed to reserve scratch area, disabling kexec handover` in the kernel log). With kdump gone it
succeeded, and about 1.5 GB ended up in a contiguous-memory (CMA) pool that the GPU can't allocate
from. `free` still counted it as free, so the box claimed 1.6 GB free while llama-server failed with
Vulkan allocation errors and the OOM killer ran. What gave it away was `free_cma:389516` (pages) in the
kernel's OOM report. With `kho=off` the pool is gone and the model loads.

### Where all 16 GB goes

| | MB | |
| --- | --- | --- |
| RAM shared by Linux and the GPU | 15,205 | Was 14,693 with kdump |
| Fixed VRAM carve-out | 512 | Not wasted: the GPU fills about 500 MB of it |
| Firmware | ~280 | |
| Kernel and its page tables | ~390 | Mostly the ~1.6% of RAM Linux needs to keep track of every page |

There's nothing big left to reclaim. No background service of any size is running, and raising
`gttsize` doesn't create memory: the GPU peaks at about 14,240 MB, so RAM runs out before that limit.

## Rare wrong results: finding a GPU voltage fault

**The short version:** with all 40 compute units on, the governor's default 960 mV at 2000 MHz was very
likely too little for my board. Nothing crashed and nothing was logged. The GPU just gave a wrong
answer now and then. Raising the top two voltage points stopped it in every test since. If you've
unlocked the extra units, test yours too.

### What it looked like

I found it while generating video with
[panorama_dream](https://github.com/JesseCake/panorama_dream), not with the language model:

- Two frames in a 384-frame render came out broken. Running one of them again, from the same inputs,
  worked every time.
- Repeating identical frames and comparing them bit for bit turned up smaller errors, too small to
  notice by eye.
- The kernel log showed no GPU faults or resets.

A language model uses the same GPU, so it could be affected too: at worst an odd word that sends the
answer somewhere strange. I haven't caught llama.cpp doing it at 960 mV, but one answer did change
when I tried 950 mV. Don't blame every odd answer on this, though. If the same prompt goes wrong every
time, look at the model or its settings.

### How I tracked it down

The method was to do the same work repeatedly, compare every bit, stop at the first difference, and
change one thing at a time.

| Suspect | Test | Result |
| --- | --- | --- |
| My [torchvulkan fork](https://github.com/JesseCake/torchvulkan) | Same frames on stock torchvulkan | Stock failed too, at frame 9. **Not the cause** |
| CPU and GPU work overlapping | Wait for each batch to finish | Still failed, at frame 3. **Not the cause** |
| Automatic kernel tuning | Check whether its choices changed during a run | They didn't. **Not the cause** |
| One particular operation | Run 11 operations separately | Attention failed twice and convolution once, so not tied to one |
| Clock and voltage | Hold a steady 1700 MHz at 920 mV | **No faults** in about 19 minutes |
| Voltage at the top | Raise it, with the governor running normally | **No faults** in 10 minutes |

Before and after, on the two tests:

| Test | Default voltage | Raised voltage |
| --- | --- | --- |
| 10 minutes of mixed operations (about 110,000 runs) | 3 faults | 0 |
| Repeating the same video frames | Failed at frames 193, 3 and 9 in three separate runs | 220 frames identical, then stopped by hand |

### What caused it

Very likely too little voltage for the speed. The GPU was running 40 units where the factory enables
24, and the voltage sags a little under load.

This is strong evidence, not proof. Faults this rare can hide from a short test, and I didn't test the
compute units one at a time, so one weak unit that only fails at low voltage is still possible. If you
suspect that, [bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock) has a health test that
checks each pair.

The governor may also play a part. It sets the voltage before the clock in both directions, so when it
slows down, the voltage drops slightly before the speed does. While throttling it moves in small steps,
so I think this matters less than the voltage itself.

### What I changed in the governor

Only the top two points in `/etc/cyan-skillfish-governor-smu/config.toml`. The governor draws a straight
line between points, so this raises everything above 1700 MHz.

| Clock | Default | Now |
| --- | --- | --- |
| 1700 MHz and below | 920 mV at 1700 | unchanged |
| 1850 MHz | 930 mV | **970 mV** |
| 2000 MHz | 960 mV | **1000 mV** |

```toml
[[safe-points]]
frequency = 1850
voltage = 970

[[safe-points]]
frequency = 2000
voltage = 1000
```

Back up the file, edit the two existing points while the GPU is idle, then restart the governor:

```bash
sudo cp /etc/cyan-skillfish-governor-smu/config.toml{,.bak}
sudo nano /etc/cyan-skillfish-governor-smu/config.toml
sudo systemctl restart cyan-skillfish-governor-smu
```

To undo it, copy the `.bak` file back and restart the governor again.

The [community documentation](https://elektricm.github.io/amd-bc250-docs/bios/overclocking/) also gives
1000 mV as a safe starting point for 2000 MHz. The cost is heat, roughly 8% more power at the top speed.
The governor still throttles at 85 °C, so a long job settles at whatever speed the cooling can hold. My
frame test spent most of its time between 1700 and 1900 MHz, with a brief peak of 92 °C.

### Watching it live

Temperatures, power, GPU voltage, and GPU and CPU clocks, twice a second:

```bash
watch -n 0.5 'sensors k10temp-pci-00c3 amdgpu-pci-0100 | grep -E "Tctl|edge|PPT|vddgfx"; awk "{printf \"GPU clock: %d MHz\n\", \$1/1000000}" /sys/class/drm/card*/device/hwmon/hwmon*/freq1_input; grep MHz /proc/cpuinfo | awk "{printf \"%.0f \", \$4} END{print \"MHz\"}"'
```

| Reading | What it is |
| --- | --- |
| `Tctl` | CPU temperature |
| `edge` | GPU temperature, which the governor throttles on |
| `vddgfx` | GPU voltage |
| `PPT` | Power draw |

If `sensors` can't find those names, run it on its own to see what yours are called.

**The voltage reads lower than you set it, and that's normal.** Some is lost on the way to the chip when
it draws a lot of current. My 1000 mV reads about 960 to 990 mV under load, while 700 mV at idle reads
699.

### Testing your own board

[`tools/gpu_repeat_test.py`](tools/gpu_repeat_test.py) is the mixed test above. It needs PyTorch and
torchvulkan, and
[my PyTorch guide](https://github.com/JesseCake/bc250_mesa_pytorch_acceleration) covers installing them.
Stop llama-server first, then run it with that environment's Python:

```bash
python tools/gpu_repeat_test.py 10    # minutes; stops at the first wrong result
```

- **It finds a fault:** add 10 to 25 mV to the top points and try again, or lower `max` under
  `[frequency-range]` to 1700, which was clean on my board and runs cooler. The community documentation
  gives 1129 mV as the limit never to exceed, but heat will probably stop you well before that.
- **It's clean:** a good sign, not a guarantee. Mine took anywhere from seconds to several minutes to
  fail, so run it for longer if you want to be surer.
- **To test one fixed speed,** lower `max` rather than using the governor's `SetTestMode`. On the version I
  run, `SetTestMode` turns off the heat throttle. Leaving it straight from 2000 MHz also probably caused
  a hard freeze here.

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

I'm on build `b13731` (27 December 2026). Multi-token prediction and the shared context pool (below) need
a recent one. Updating changes the build number, so the prompt cache plugin forgets its saved files and
each agent's first message is slow once.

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
  -c 131072 --parallel 3 --kv-unified --kv-unified-per-slot 112640
  --ctx-checkpoints 32 -ctk q4_0 -ctv q4_0
  -ub 1024
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01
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
| `-c 131072 --parallel 3 --kv-unified` | Three slots sharing one pool of 128K tokens, each taking only what it needs ([why three](#slots-why-three-and-who-uses-which)). Without `--kv-unified` the context is split evenly, and what one slot doesn't use is wasted |
| `--kv-unified-per-slot 112640` | The most any one slot can take: 110K. The 18K left over is room for the speakers' 15K start beside the longest possible chat. It's also the context size Hermes sees |
| `--ctx-checkpoints 32` | Snapshots kept per slot, for going back to an earlier point in a conversation. 32 is the default. They're about 68 MB each, so lower this if memory runs out ([more](#context-size-and-why-memory-still-grows)) |
| `-ctk q4_0 -ctv q4_0` | The KV cache (the model's working memory for a conversation) at 4 bits. This model only keeps a KV cache in 10 of its 41 layers (the rest are a recurrent kind), so at 4 bits a token costs about 7.7 KB including the drafter's share, and 128K tokens fit in about 1 GB. I haven't noticed a quality cost |
| `-ub 1024` | How many prompt tokens go through the GPU at once (default 512). Reads prompts about 13% faster for about 375 MB more memory. Bigger is no faster: [the measurements](#prompt-batch-size--ub) |
| `--temp 1.0 --top-p 0.95 --top-k 20` | The model's recommended sampling for thinking mode. My Hermes profiles don't set their own, so these apply |
| `--min-p 0.01` | Drops very unlikely tokens. Half of [Unsloth's advice](https://unsloth.ai/docs/models/qwen4) for the smallest quants, which they found sometimes loop. I dropped the other half, a presence penalty: [why](#looping-and-sampling) |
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
| KV cache, 128K shared at 4 bits, plus the drafter's | about 1 GB |
| Vision projector (8-bit) | ~0.6 GB |
| Compute buffers (main model, drafter, vision) | about 1.1 GB on the GPU |
| Recurrent-state snapshots | none at first, then about 68 MB each, up to 32 per slot; many end up in swap ([why](#context-size-and-why-memory-still-grows)) |
| Available for the page cache (the embedding table) | ~1.1 GB after loading, about 50 MB once a few conversations have run |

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
  -c 131072 --parallel 3 --kv-unified --kv-unified-per-slot 112640 \
  --ctx-checkpoints 32 -ctk q4_0 -ctv q4_0 \
  -ub 1024 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.01 \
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
    extra_body: {id_slot: 1, cache_prompt: true}   # 1 for the chats, 2 for the speakers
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

## Slots: why three, and who uses which

A slot is one conversation's place in llama-server, with its own KV cache. A slot that's asked to
serve a different conversation has to throw its cache away and read the new prompt from the start.
A Hermes prompt is big: the system prompt, the tools and skills come to 12-20K tokens before anyone
says anything, and at the ~550 tokens a second I measured before
[tuning the batch size](#prompt-batch-size--ub) that's **20-40 seconds** to read. It's a little quicker
now, but still a long wait.

So the slots are split by who's talking:

| Slot | Who uses it |
| --- | --- |
| 0 | Background jobs, for everyone |
| 1 | The chats: Telegram and the desktop app, for both people |
| 2 | The speakers |

The speakers get a slot to themselves so they're always ready: nobody waits 30 s after saying the
wake word.

### Where background jobs go

Hermes also runs small jobs alongside a conversation: titling a chat, compressing a long one, the
memory plugin learning from what was said, the gym tracker's filing helper. They all go to **slot 0**,
whichever conversation they're working for, so they never land on a conversation and knock it out.

This is set per task under `auxiliary:` in each profile, the same in all of them:

```yaml
auxiliary:
  title_generation:
    extra_body: {id_slot: 0}
  compression:
    extra_body: {id_slot: 0}
  # ... and so on for each task
```

I used to have two slots of 80K and send each job to the *other* conversation's slot. A gym log from a
speaker then wiped the chat on the desktop, and its next message took 20-48 s to read it all again.

### One pool, and why the order matters

The three slots share 128K tokens (`--kv-unified`). A speaker's conversation needs about 15K and a
background job a few K, so a chat can grow to about 110K, where two fixed halves of 160K stopped it at 80K.

When the pool is full, llama-server empties an idle slot, **lowest number first**. So the numbers are in
order of what I mind losing least: background jobs, then chats, and the speakers last. In my test the
pool overflowed with 40K in slot 0, 115K in slot 1 and 16K in slot 2, and only slot 0 was emptied.

If the speakers' slot is ever emptied, the prompt cache plugin sees that when a speaker wakes and loads
its start back then, in about a second. It doesn't do it sooner, because whoever filled the pool still
needs the room.

What the pool can't do is hold two very long conversations at once. The chats share a slot anyway, so
for me that was already the case.

## The prompt cache: why it matters most

Slots aren't enough on their own: two people chatting share slot 1, and every switch between them
would mean another 20-40 s read. The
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
- **It copes with the shared pool.** It notices when llama-server has emptied a slot, and if there's no
  room to load a start back it empties the background slot first, then an idle chat, never the speakers.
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

## Tuning log: squeezing out the last drop

What I measured, what I kept and what I didn't, from a day of tuning on 27 December 2026. Everything
here ran the real llama-server command on a spare port with every slot, vision and drafting on. That day
the setup was two fixed slots of 80K; the [shared pool](#three-slots-in-a-shared-pool) came at the end of it.
`llama-bench` can't reproduce that mix, and the mix is what runs out of memory.

| Tried | Result | Kept? |
| --- | --- | --- |
| Removing kdump | +512 MB of RAM, but only together with `kho=off` | Yes |
| Removing kdump *without* `kho=off` | About 1.5 GB locked away; the model wouldn't load | No |
| `-ub 768` | 6% faster prompts, less than 1024 gives | No |
| **`-ub 1024`** | **13% faster prompts, ~375 MB more** | **Yes** |
| `-ub 1536` | No faster than 1024; 12 MB of RAM left | No |
| `-ub 2048` | Not run: by the trend it needs ~750 MB more than 1024, which isn't there | No |
| `--spec-draft-n-ubatch 512` | 2.5% faster prompts for ~190 MB | No |
| 98K context per slot | Loaded and passed a short benchmark, then crashed as the slots filled | No |
| llama.cpp `b13185` → `b13731` | Same speed within a few percent; brings a cheaper shared pool | Yes |
| Three slots sharing 160K | Works, but down to 11 MB of RAM with the pool full | No |
| **Three slots sharing 128K** | **A chat can reach ~110K instead of 80K** | **Yes** |
| `--min-p 0.01 --presence-penalty 1.5` | No loops with or without them; the penalty made spoken replies wordier | `min-p` only |
| Vision on the CPU | Not run: it uses the same RAM | No |

### Prompt batch size (`-ub`)

`-ub` is the physical batch: how many prompt tokens the GPU works on in one go. It matters here because
an agent's prompt is long and its answers are short. Each test read 8K-token prompts with nothing
cached and wrote 256 tokens; "two slots" is one such prompt on each slot at once.

| `-ub` | One slot | Two slots (each) | Both finished in | Lowest available RAM |
| --- | --- | --- | --- | --- |
| 512 (default) | 651 tokens/s | 417 / 478 | 32.5 s | 512 MB |
| 768 | 689 | 426 / 326 | 31.1 s | 294 MB |
| **1024** | **739** | **466 / 530** | **29.4 s** | 151 MB |
| 1024, drafter's batch 512 | 758 | 481 / 540 | 28.8 s | 25 MB |
| 1536 | 718 | 470 / 533 | 29.7 s | 12 MB |

The 512 row is the average of two runs, which agreed within about 1%. The others are single runs, so
don't read much into gaps of a few percent. Generation speed didn't change in any consistent way.

`-ub` is the only batch setting I changed: `-b`, the logical batch, stays at its default of 2048.

### Context size, and why memory still grows

The KV cache is allocated in full when the server starts, so I expected memory use to be flat after
that. It isn't. Most of this model's layers are recurrent, and a recurrent state can't be rewound to an
earlier token the way a KV cache can. So llama.cpp keeps snapshots ("context checkpoints") as a
conversation grows: up to 32 per slot, at least 8,192 tokens apart by default. They come out of
ordinary RAM, and Linux moves many of them to swap. They're about **68 MB each**, measured from a saved
slot (21 of them made 1.4 GB); I'd first guessed 22 MB. A conversation of many short turns collects them
faster than one long prompt does, since recent turns aren't held to the 8,192 spacing. GPU memory also rose by 200-300 MB while the slots filled.

**A setup that loads and benchmarks fine can therefore still crash mid-conversation.** The test that
counts is filling both slots at the same time:

| Per slot | Test | Result |
| --- | --- | --- |
| 98K (`-c 196608`) | 90K tokens into both slots | Killed by the kernel, with ~3.4 GB of swap still free |
| **82K (`-c 163840`)** | 75K tokens into both slots, then an image | Survived |

At 82K the lowest available RAM was 43 MB there, and 15 MB later in the day. That's very tight, and I
accept it to keep both the speed and the context. If llama-server gets killed on your board
(`journalctl -k | grep -i "out of memory"`), go back to `-ub 512` first.

Prompts also read more slowly as they grow: with 75K tokens going into both slots at once, each
averaged about 340 tokens/s.

### Three slots in a shared pool

Same model and settings, three slots with `--kv-unified`, on build `b13731`:

| | 160K pool |
| --- | --- |
| Available RAM after loading | 1.2 GB (634 MB with two fixed 80K slots on the same build) |
| Reading 8.5K tokens | 711 tokens/s |
| Reading one long chat | 115K tokens; still averaging 624 tokens/s at 82K |
| Loading the speakers' start back | 0.5 s for 15.9K tokens, with room in the pool |
| An image, with the pool nearly full | Read correctly, 4.4 s |
| Lowest available RAM | 11 MB |

11 MB is too close, so I run 128K, which should free about 250 MB. **I haven't filled the 128K pool, or
run a chat long enough to collect all 32 checkpoints**, so if it runs out of memory on your board, lower
`--ctx-checkpoints` or `-c` first.

I'd tried a shared pool before, on an older build, and dropped it: it cost about 400 MB more than fixed
slots. On this build that cost didn't show up when loading.

Changing `-c` has a second cost: the prompt cache plugin ties its saved files to the context size, so
every agent's saved start has to be read and saved again. Changing `-ub` or the sampling doesn't.

### Vision: why not move it to the CPU?

The projector's weights and work buffer take about 860 MB, so moving them off the GPU
(`--no-mmproj-offload`) looks like free memory. It isn't: CPU and GPU share the same 16 GB. The one
difference is that CPU memory can be swapped out while no image is being read. But then an image has to
pull all of it back in at the worst moment, and would be processed on the CPU. I look at images often,
so I didn't pursue it.

If you **never** use images, leave out `--mmproj` altogether. That really does free the 860 MB: on
paper about 110K more tokens of context in total. I haven't tested that, so fill both slots first.

### Looping and sampling

Very small quants can get stuck repeating themselves, often while thinking.
[Unsloth's Qwen4 guide](https://unsloth.ai/docs/models/qwen4) says so about this exact quant and
recommends `min_p=0.01` with `presence_penalty=1.5`. I compared that with the settings I had
(`min_p=0.0`, no penalty) on puzzles, code, a contradictory problem and open-ended planning, with
thinking on and a limit of 4,000-6,000 tokens:

| 14 runs each | Before | Unsloth's advice |
| --- | --- | --- |
| Loops | 0 | 0 |
| Finished within the limit | 13 | 12 |
| Average generation speed | 46.1 tokens/s | 44.7 tokens/s |

Every puzzle answer was right with both; I didn't grade the meal plans. So I couldn't make it loop
either way, and **this doesn't show that the change fixes looping**. The
three unfinished runs were all the same meal-planning question, which ran into the token limit while
still trying new combinations.

I ran both settings for a few hours, then removed the penalty. It marks down any word used recently,
and on the speakers that showed: replaying short time questions 96 times each way, replies averaged
10.9 words with both settings against 7.7 before, with extras like "How can I help you today?". It
didn't affect accuracy: 39 of 96 answers weren't the exact time, against 38 before, so that's the small
quant's own weakness. I kept `min_p=0.01`, which made no difference in a smaller replay.

If yours does loop, try `--presence-penalty 1.5`, or set it for one agent through `extra_body` in its
Hermes config. `--reasoning-budget N` is another
option for runaway thinking, since it caps it outright. I haven't tested it.

### Heat is the next limit

Reading a long prompt takes the chip from about 55 °C to 85 °C within one 16-second test, and the
longest runs reached 91 °C. The governor throttles at 85 °C, so better cooling (paste, heatsink
contact, airflow) may now do more for prompt speed than any setting. I haven't measured how much.

## Numbers

Measured on this setup (generation speed in tokens a second, from a short prompt, before the
[sampling and batch changes](#tuning-log-squeezing-out-the-last-drop)):

| | Chat (temp 1.0) | A list | Code |
| --- | --- | --- | --- |
| Without multi-token prediction | 64 | 64 | 64 |
| With it (the settings above) | 67-73 | 84-87 | 89-92 |

| | |
| --- | --- |
| Reading a prompt (8K tokens, `-ub 1024`) | ~740 tokens/s on one slot; ~470-530 each with both slots busy |
| Reading a prompt before that (`-ub 512`) | 651 tokens/s for 8K tokens; an earlier test read 13.9K in 25 s (~550 tokens/s) |
| Reading 75K tokens into both slots at once | ~340 tokens/s each |
| Loading a saved start from the SSD | 0.5-1.3 s for 11-21K tokens |
| Saving a start | 2-2.5 s, 450-525 MB |
| Loading the model | ~20 s when I first measured it; ~35 s in the latest tests |
| Speech-to-text (Parakeet, on the Jetson's CPU) | ~0.1 s for a spoken command |

## Things I tried that didn't pay off

- **A bigger context.** 96K per slot fit, but left too little memory for the embedding table's page
  cache: disk reads went from a few MB/s to hundreds and generation slowed to a crawl. I tried again
  with the 512 MB from the kernel, and it crashed once both slots filled up
  ([details](#context-size-and-why-memory-still-grows)). Sharing one pool gave a longer chat instead.
- **An even bigger prompt batch.** Past `-ub 1024` it costs memory and gains nothing
  ([details](#prompt-batch-size--ub)).
- **Splitting a bigger quant over two boards** with llama.cpp's RPC: `UD-Q3_K_XL`, part of it on the
  Jetson, over gigabit Ethernet. It ran, but read prompts at 418 tokens/s and wrote at 29, against about 740
  and 65 for the 2-bit one on the BC-250 alone.
- **Greedy MTP drafting with 3 guesses.** Faster for code, slower for chat at temperature 1.0. Two
  probabilistic guesses is better all round.
- **Smaller KV formats** ("TurboQuant" and friends) need forks of llama.cpp; mainline's `q4_0` was
  enough.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Everything suddenly crawls, and `vmstat 2` shows `bi` (disk reads) in the hundreds of MB/s | Memory too tight for the embedding table's page cache. Drop the context, use the 8-bit vision projector, or check for something else using RAM |
| llama-server fails to start with a Vulkan allocation error | A buffer didn't fit; usually the drafter's (`-ctkd`/`-ctvd q4_0`, `--spec-draft-n-ubatch 128`) or too much context |
| llama-server is killed in the middle of a long conversation | Out of memory as the slots filled: `journalctl -k \| grep -i "out of memory"`. Lower `--ctx-checkpoints` or `-c`, or go back to `-ub 512` |
| The model stopped loading after removing kdump, though `free` shows plenty of memory | KHO has taken it: look for a large `CmaFree` in `/proc/meminfo`, and add `kho=off` ([why](#getting-512-mb-back-from-the-kernel)) |
| The GPU only has ~7 GB | The kernel parameters above aren't applied: `cat /proc/cmdline` |
| A one-off odd answer, a blank image or a NaN that doesn't happen again on a retry, with nothing in the logs | Possibly too little GPU voltage: see [rare wrong results](#rare-wrong-results-finding-a-gpu-voltage-fault) |
| Slow, and the GPU shows 24 CUs | The CU layout isn't being restored at boot: check `bc250-cu-live-manager.service` |
| The first message after a quiet spell takes 20-40 s | The start isn't saved or was changed (a skill or tool edit): `hermes llama-cache status` |
| Hermes reports the wrong context size | `--alias` missing, or a stale entry in `~/.hermes/cache/endpoint_model_metadata.json` |
| The cache plugin says it's off | With llama-swap, Hermes isn't using the `/upstream/qwen4-q2` address; or `--slot-save-path` is missing |
