# Inkling 2 Mini on RTX 3060 6GB (`llama.cpp`)

## TL;DR
* **Rig:** RTX 3060 6GB (6144 MB, ~2–5 MB idle) + 32 GB Dual-Channel DDR4 @ 3200 MT/s on CachyOS (`llama.cpp` `1.1.0-dev`, build `12924`).
* **Model:** `Inkling-2-Mini-APEX-I-Compact` (`blk.6–17` looped 3× per token; non-uniform APEX layer sizes).
* **Speed vs. Context:** Scaling from **12.25 tok/s at 100k** (4 looped layers on GPU) up to **19.20 tok/s at 16k** (8 looped layers on GPU), with **40k–50k (~16.6–17.0 tok/s)** acting as a balanced sweet spot.
* **VRAM Wall:** Passing runs used **~5.4–5.7 GB**; pushing more looped layers for a given context caused compute-buffer OOMs (`graph_reserve`).
* **Watch-outs:** Seen one `????` gibberish collapse (~1k tokens) and occasional wrong answers on longer reasoning chains (>6k tokens).
* **Up Next:** Multi-run averaging for variance + real **Pi** tool-calling and skills testing.

Exploratory `llama.cpp` benchmarks for **Inkling 2 Mini (`APEX-I-Compact`)** on a 6 GB laptop GPU paired with 32 GB dual-channel DDR4 RAM, adapted from a [Qwen 3.6 35B A3B 6GB VRAM Reddit post](https://www.reddit.com/r/LocalLLaMA/comments/1t2zapy/pushing_a_5yearold_6gb_vram_laptop_to_its_limits/).

## Hardware & Environment
* **GPU:** NVIDIA RTX 3060 Laptop (6144 MB VRAM, ~2–5 MB at idle)
* **RAM:** 32 GB Dual-Channel DDR4 @ 3200 MT/s
* **OS:** CachyOS Linux
* **Runtime:** `llama.cpp` `1.1.0-dev` (build `12924`, commit `c7a9208f7`)

## Architecture Notes
Inkling 2 Mini uses 24 blocks where middle layers (`blk.6–17`) loop **3× per token**, and APEX quantization does not keep every layer at a uniform size. Offloading outer 1× expert layers to system RAM via `-ot` while keeping as many `blk.6–17` experts in VRAM as memory allows helps balance speed against the 6 GB VRAM ceiling (~5.4–5.7 GB used across passing runs).

## Results Summary (`"List the first 100 primes"`)

| Run | Context | GPU Looped (`6–17`) | Start → Later (`tok/s`) | Tokens & Time | Avg (`tok/s`) | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `100k` | `11–14` (4) | `13.36` → `12.25` | `3,320` / `4m 30s` | **12.25** | Correct |
| **2** | `80k` | `10–14` (5) | `14.60` → `13.25` | `3,881` / `4m 50s` | **13.35** | Correct |
| **3** | — | — | `15.70` → — | `~1k` (`????`) | — | Gibberish (`????`) |
| **3.5** | `60k` | `10–15` (6) | `15.70` → `15.50` | `2,258` / `2m 25s` | **15.54** | Correct |
| **4** | `50k` | `9–15` (7) | `17.55` → `16.50` | `5,507` / `5m 31s` | **16.60** | Correct |
| **5** | `40k` | `8–15` (8) | — | — | — | OOM (`445.81 MiB` pp buffer) |
| **5.5** | `40k` | `10–16` (7) | `17.20` → `17.10` | `5,244` / `5m 08s` | **17.01** | Correct |
| **6** | `30k` | `9–16` (8) | `18.80` → `18.95` | `6,639` / `5m 49s` | **18.98** | Wrong (1 extra prime) |
| **7** | `20k` | `8–16` (9) | — | — | — | OOM (`309.31 MiB` pp buffer) |
| **7.5** | `20k` | `9–16` (8) | `19.50` → `19.09` | `1,325` / `1m 09s` | **19.19** | Correct |
| **8** | `16k` | `9–16` (8) | `19.20` → `19.20` | `6,395` / `5m 33s` | **19.20** | Wrong (2 extra primes) |

## Caveats & Next Steps
* Single-pass exploratory runs with constant base flags (`--cache-reuse 256`, `--batch-size 512`, `--cache-ram 4096`, CPU thread ranges), adding/removing ~1 expert layer per 10k context shift until hitting compute-buffer OOMs above ~5.7 GB.
* **Next:** Run repeated trials on identical configs to average results and measure variance, then test real tool-calling and skills with **Pi**.
