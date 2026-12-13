# Running Qwen4-35B-A3B on an 8 GB Laptop GPU (Ubuntu + llama.cpp)

A reproducible setup for running **Qwen4-35B-A3B** (Unsloth `UD-IQ4_XS` GGUF, about 31 GB on disk) on
an 8 GB laptop GPU under Ubuntu. It uses `llama.cpp`'s GPU MoE expert cache (`--moe-cache-mib`) and lazy,
memory-mapped loading (`--lazy-mode on`), then checks the result through the local OpenAI-compatible API,
including a strict JSON-schema test.

Inspired by an XDA Developers walkthrough by Abhinav Raj, which ran the same model on an 8 GB laptop GPU
under Windows. This repository is the Ubuntu replication, with the tuner run, the server log and the test
outputs kept in full.

---

## Test machine and results

| | |
|---|---|
| Machine | Lenovo LOQ 15IRX9, Ubuntu 24.04.3 LTS |
| CPU | Intel Core i7-13650HX, 20 threads (server uses 18) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (8,188 MiB); driver 595.112.07, CUDA 13.2 |
| RAM | 24 GB (23 GiB usable), NVMe SSD |
| llama.cpp | build 13209, commit `a48159cd9` |

| Measurement | Value | Source |
|---|---|---|
| Tuner, measured run at the chosen setting | 37.2 tok/s, 90% expert-cache hits | [moe-cache-tune_script_run_output.txt](moe-cache-tune_script_run_output.txt) |
| Tuner, predicted with a warm cache | 39.5 tok/s | same |
| Generation through the API (three ~350-token answers) | 27.2, 31.3, 34.4 tok/s | [measured_run_2026-12-13.txt](measured_run_2026-12-13.txt) |
| GPU memory, `llama-server` | 6,564 MiB (6,875 MiB used in total, of 8,188) | `nvidia-smi` in [console_outputs.txt](console_outputs.txt) |
| System RAM | 18 GiB still available; the process holds about 1.3 GiB of its own memory (the rest of its RSS is the memory-mapped model file in page cache) | [measured_run_2026-12-13.txt](measured_run_2026-12-13.txt) |
| Time to load | about 14 s to "listening" | server log in [console_outputs.txt](console_outputs.txt) |

Your numbers will differ: speed depends on PCIe upload speed, RAM bandwidth and how much VRAM is free.
That is why Step 3 runs the tuner rather than copying these flags.

---

## Prerequisites

1. NVIDIA driver and CUDA toolkit working on Ubuntu (`nvidia-smi` shows the GPU).
2. `llama.cpp` built with CUDA at `~/llama.cpp`:

   ```bash
   git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
   cd ~/llama.cpp
   cmake -B build -DGGML_CUDA=ON
   cmake --build build --config Release -j "$(nproc)"
   ```

3. About 31 GB of free disk space for the model.

---

## Step 1: Create a Python virtual environment

One environment covers the Hugging Face download and the test scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Step 2: Download the model

The `UD-IQ4_XS` quant comes as two files: a 20 GB shard with the attention and expert weights and an
11 GB shard with the embedding table. Point `llama.cpp` at the first file; it finds the second.

```bash
mkdir -p ~/models/qwen4-35b
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "*UD-IQ4_XS*.gguf" \
  --local-dir ~/models/qwen4-35b
```

You should end up with:

```text
~/models/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf   (20 GB)
~/models/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf   (11 GB)
```

---

## Step 3: Let the tuner pick the MoE cache size

The model has about 16 GiB of expert weights, far more than an 8 GB GPU holds. `-cmoe` keeps the experts
in system RAM, and `--moe-cache-mib` reserves part of the VRAM as a cache for the experts that are used
most. `--moe-cache-cpu-share` decides how much of the cached work runs on the CPU instead.

`llama.cpp`'s `scripts/moe-cache-tune.py` measures your machine and recommends both values:

```bash
cd ~/llama.cpp
python3 scripts/moe-cache-tune.py \
  --out tune-qwen4 \
  ./build/bin/llama-server \
  -m ~/models/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -cmoe \
  -ngl 99 \
  --fit off \
  --lazy-mode on \
  -c 8192 \
  -t "$(nproc --ignore=2)"
```

On the test machine it measured uploads at 6.3 GiB/s and CPU expert throughput at 15.6 GiB/s, and recommended:

```text
recommended: --moe-cache-mib 3968 --moe-cache-cpu-share 0 (39.5 t/s)
```

The full table is in [moe-cache-tune_script_run_output.txt](moe-cache-tune_script_run_output.txt). Use
your own result in Step 4.

---

## Step 4: Add launcher functions to `~/.bashrc`

Copy the two functions from [bashrc_update.txt](bashrc_update.txt) into `~/.bashrc`. They start and stop
an OpenAI-compatible server on `http://127.0.0.1:9090/v1`:

```bash
llm-qwen4() {
  echo "Starting Qwen4-35B-A3B (UD-IQ4_XS) on http://127.0.0.1:9090 ..."
  ~/llama.cpp/build/bin/llama-server \
    -m ~/models/qwen4-35b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    -cmoe \
    -ngl 99 \
    --fit off \
    --moe-cache-mib 3968 \
    --moe-cache-cpu-share 0 \
    --lazy-mode on \
    -fa on \
    -ctk q8_0 -ctv q8_0 \
    -c 8192 \
    -np 1 \
    -t "$(nproc --ignore=2)" \
    --jinja \
    --reasoning off \
    --temp 0.7 \
    --top-p 0.8 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 1.5 \
    --port 9090
}

llm-stop() {
  pkill -f "llama-server.*--port 9090"
}
```

| Flag | Why |
|---|---|
| `-cmoe`, `-ngl 99` | Experts stay in system RAM; every other layer goes to the GPU |
| `--moe-cache-mib 3968`, `--moe-cache-cpu-share 0` | The tuner's result from Step 3 |
| `--lazy-mode on` | Memory-maps the weights and reads them as needed, so 31 GB of files fit alongside 24 GB of RAM |
| `-fa on`, `-ctk q8_0 -ctv q8_0` | Flash attention and an 8-bit KV cache, to save VRAM |
| `-c 8192`, `-np 1` | One 8K-token conversation at a time |
| `--jinja`, `--reasoning off` | The model's own chat template, with thinking turned off for direct answers |
| `--temp` … `--presence-penalty` | Sampling settings |

Reload the shell and start the server:

```bash
source ~/.bashrc
llm-qwen4
```

It is ready when the log shows `listening on http://127.0.0.1:9090` (about 14 s on the test machine).
`curl http://127.0.0.1:9090/health` returns `{"status":"ok"}`.

### Log messages you can ignore

- `model has unused tensor blk.40.…`: the file includes an extra layer (`nextn`, used for multi-token
  prediction) that this server setup does not use.
- `tensor overrides to CPU are used with mmap enabled`: expected with `-cmoe` and `--lazy-mode on`.
- `no API key is set and CORS allows all origins`: harmless while the server listens on `127.0.0.1` only.
  If you add `--host 0.0.0.0` to reach it from another machine, also set `--api-key`.

---

## Step 5: Test it through the OpenAI API

In a second terminal, with `.venv` activated:

```bash
python test_model.py        # plain chat completion
python test_structured.py   # strict JSON schema, validated with Pydantic
```

[test_structured.py](test_structured.py) sends a synthetic database incident (no real system or data) and
asks for a triage report that must match a Pydantic schema. `llama-server` turns the JSON schema into a
grammar, so the output always parses.

**What the schema does not check.** In the recorded run the report validated, but
`probable_root_cause` stopped at exactly 200 characters, the schema's `max_length`, in the middle of a
number: `(98/1`. In an earlier run the same field ended in two Chinese characters, `锁争`, the start of
"lock contention". The grammar enforces the shape and the length; it does not check that a sentence is
complete, what language it is in, or whether it is right. Validate content separately,
or allow room in length limits. See [console_outputs.txt](console_outputs.txt).

---

## Why bother? A 7B model against Qwen4-35B-A3B on the same incident

A 7B model is much easier to run, so does the bigger model earn the effort? [compare_repeat.py](compare_repeat.py)
gives both models the same synthetic incident: four signals, one real cause (a batch job locking a
table and exhausting the database pool) and one red herring (a small Redis cache dip 20 minutes
earlier). Each model answers 5 times in each of three versions:

- **original:** the prompt in [compare_7b_vs_qwen4.py](compare_7b_vs_qwen4.py), which has hints ("unindexed", "remained normal").
- **neutral:** the hints removed; the model must infer them from the numbers and the timeline.
- **shuffled:** neutral, but listed out of time order, with the cache signal last.

A run is correct when it names the batch job as the cause **and** the cache dip as the red herring.
Each model had the GPU to itself (`llm-stop` before the 7B runs; the 7B unloaded from Ollama before
`llm-qwen4`), temperature 0.2.

The incident is an online shop: a scheduled order-reconciliation batch job runs bulk updates on the
`order_items` table, the PostgreSQL pool fills, and the checkout API starts returning 504s.

| Version | Qwen2.5-7B (Ollama, Q4_K_M, fully in VRAM) | Qwen4-35B-A3B (llama.cpp) |
|---|---|---|
| original | 0 / 5 | 3 / 5 |
| neutral | 0 / 5 | 3 / 5 |
| shuffled | 0 / 5 | 4 / 5 |
| **Total** | **0 / 15** | **10 / 15** |
| Time per answer | about 3.8 s | about 14 s |

What the runs show:

- **The 7B blamed the cache in 14 of 15 runs, in every order**, and in the 15th named the API gateway,
  a symptom. Its explanation was that the cache dip pushed load onto the database, although the dip
  came 20 minutes before the batch job and the latency barely moved.
- **Qwen4 named the batch job in 10 of 15 runs** and walked the timeline: job at 14:00, lock waits at
  14:02, pool exhausted, 504s at 14:03. In the other 5 it blamed the cache, but with an argument an SRE
  might make: the batch job is scheduled and routine, so the TTL cleanup is the unusual change. The
  incident is less clear-cut than it looks.
- **The 7B is about 3.7 times faster.** For a quick summary that matters; for a decision that has to
  be right, it doesn't.
- **Wording moves the score.** The first version of this test (13 Dec 2026), the same four signals with
  different system and table names, gave Qwen4 15 of 15 and the 7B 4 of 15. The gap held when the
  incident was rewritten; the exact numbers did not. Fifteen runs on one incident are not a stable
  score, so quote the gap, not the percentages.

Limits: one synthetic incident, one 7B model, 15 runs each, temperature 0.2. This shows a difference on
this kind of task; it is not a general benchmark. Raw answers: `compare_repeat_results_7b.jsonl`,
`compare_repeat_results_qwen4.jsonl`; console output: `compare_repeat_output_7b.txt`,
`compare_repeat_output_qwen4.txt`.

To repeat it (the two models don't fit in 8 GB together, so run one at a time):

```bash
llm-stop                                   # free the GPU for the 7B
python compare_repeat.py 5 7b
curl -s localhost:11434/api/generate -d '{"model":"qwen2.5:7b","keep_alive":0}'   # unload the 7B
llm-qwen4                                  # in another terminal; wait for "listening"
python compare_repeat.py 5 qwen4
```

---

## Where Qwen4-35B-A3B stands on public benchmarks

Checked on 13 December 2026. The model was released in December 2026; third-party results are still
coming in, so treat them as early.

**From the official model card** ([huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)):

- 35B parameters with 3B active per token: 8 routed experts plus 1 shared, out of 256. On top of that,
  a 20B n-gram embedding table and a 2B multi-token-prediction (MTP) layer, 57B in all. The MTP layer
  is the `blk.40.nextn` tensors that `llama-server` reports as unused.
- GPQA Diamond (graduate-level science questions): 86.9, as reported by Qwen.

**From third-party evaluations:**

- **Artificial Analysis Intelligence Index:** about 25 at its highest reasoning setting. Claude Haiku 5.5
  scores about 35, so on this composite index Qwen4 trails the fast commercial tier
  ([llm-stats comparison](https://llm-stats.com/models/compare/claude-haiku-5-5-vs-qwen4-35b-a3b)).
- **Agent decisions:** in Hindsight's agent-decision test it passed 86.8% of cases against 87.9% for
  Haiku 5.5, roughly level at a lower price ([Hindsight](https://hindsight.ai/oss/blog/2026/12/08/qwen4-35b-a3b-in-hindsight)).
- **Coding:** community reports find it stronger at tool use and agent loops than at agentic coding
  ([Hugging Face discussion](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/141)).

**What this suggests:** use a local model like this for frequent, short, privacy-sensitive work such as log
parsing, JSON extraction and first-pass incident triage. Send long, multi-step work, such as large
refactors, long autonomous runs and very long documents, to a frontier cloud model. Local runs have no
per-token bill, and the requests stay on your machine. That split is a judgment from the results above,
not something this repository measured.

---

## Files

| File | Contents |
|---|---|
| [bashrc_update.txt](bashrc_update.txt) | `llm-qwen4` and `llm-stop` functions for `~/.bashrc` |
| [requirements.txt](requirements.txt) | Python packages for the download and the tests |
| [test_model.py](test_model.py) | Plain chat completion test |
| [test_structured.py](test_structured.py) | JSON-schema test with Pydantic validation |
| [moe-cache-tune_script_run_output.txt](moe-cache-tune_script_run_output.txt) | Full tuner output |
| [console_outputs.txt](console_outputs.txt) | Server log, both test outputs, `nvidia-smi`, model files, `llama.cpp` version |
| [measured_run_2026-12-13.txt](measured_run_2026-12-13.txt) | API throughput and memory measurements |
| [compare_7b_vs_qwen4.py](compare_7b_vs_qwen4.py) | One-shot 7B vs Qwen4 triage comparison |
| [compare_repeat.py](compare_repeat.py) | Repeated, scored comparison (three prompt versions) |
| `compare_repeat_*` | Results and console output of the scored comparison |

---

## Acknowledgments

- **Abhinav Raj (XDA Developers)** for the original walkthrough on running Qwen4-35B-A3B on an 8 GB laptop GPU.
- **The `ggml-org/llama.cpp` contributors** for the MoE expert cache, `--lazy-mode` and `scripts/moe-cache-tune.py`.
- **Unsloth** for the `UD-IQ4_XS` GGUF quantization.
