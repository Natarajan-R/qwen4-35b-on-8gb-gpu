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
`probable_root_cause` stopped at exactly 200 characters, the schema's `max_length`, and its last two
characters were Chinese: `锁争`, the start of "lock contention". The grammar enforces the shape and the
length; it does not check the language or whether the content is right. Validate content separately,
or allow room in length limits. See [console_outputs.txt](console_outputs.txt).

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

---

## Acknowledgments

- **Abhinav Raj (XDA Developers)** for the original walkthrough on running Qwen4-35B-A3B on an 8 GB laptop GPU.
- **The `ggml-org/llama.cpp` contributors** for the MoE expert cache, `--lazy-mode` and `scripts/moe-cache-tune.py`.
- **Unsloth** for the `UD-IQ4_XS` GGUF quantization.
