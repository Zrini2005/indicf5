# IndicF5 TTS — Complete Migration Guide: Transformers 4.47 → 5.0.0

## All Issues, Root Causes, and Fixes

**Model**: `ai4bharat/IndicF5` (Indic-language TTS with CFM flow-matching + DiT backbone)  
**Dates**: February 5–6, 2026  
**Environment**: Python 3.12, torch 2.10.0, transformers 5.0.0, Gradio 6.5.1, CPU-only, Linux (WSL)  
**File Modified (backend)**: `/home/zrini/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5/b82d286220e3070e171f4ef4b4bd047b9a447c9a/model.py`  
**File Modified (frontend)**: `/home/zrini/IndicF5/app.py`

---

## Table of Contents

1. [Background: What Changed in Transformers 5.0.0](#background-what-changed-in-transformers-500)
2. [Issue #1: Meta Tensor Crash on Init](#issue-1-meta-tensor-crash-on-init)
3. [Issue #2: Missing `all_tied_weights_keys` API](#issue-2-missing-all_tied_weights_keys-api)
4. [Issue #3: Weight Loading Code Was Commented Out](#issue-3-weight-loading-code-was-commented-out)
5. [Issue #4: Weight Loading Order — Compile Before Load](#issue-4-weight-loading-order--compile-before-load)
6. [Issue #5: Weight Key Prefix Mismatch (`ema_model._orig_mod.`)](#issue-5-weight-key-prefix-mismatch-ema_model_orig_mod)
7. [Issue #6: Vocoder Weights Mixed Into EMA Model](#issue-6-vocoder-weights-mixed-into-ema-model)
8. [Issue #7: Model Reads Only Part of Input Text (Words Skipped)](#issue-7-model-reads-only-part-of-input-text-words-skipped)
   - [7a: torch.compile Backend Breaks ODE Solver](#issue-7a-torchcompile-backend-breaks-ode-solver)
   - [7b: Non-Persistent Buffers Corrupted by Meta Device Init](#issue-7b-non-persistent-buffers-corrupted-by-meta-device-init)
   - [7c: Buffer Recomputation in `__init__` Fails — Meta Tensor Error](#issue-7c-buffer-recomputation-in-__init__-fails--meta-tensor-error)
   - [7d: Print Statement Crash on Meta Tensor `.item()`](#issue-7d-print-statement-crash-on-meta-tensor-item)
   - [7e: Transformers Overwrites Buffers After `__init__` Returns](#issue-7e-transformers-overwrites-buffers-after-__init__-returns)
   - [7f: Lazy Buffer Recomputation — The Working Fix](#issue-7f-lazy-buffer-recomputation--the-working-fix)
9. [Issue #8: Gradio Microphone Input Not Working](#issue-8-gradio-microphone-input-not-working)
10. [Final model.py State](#final-modelpy-state)
11. [Summary Table](#summary-table)

---

## Background: What Changed in Transformers 5.0.0

Transformers 5.0.0 introduced **meta device fast initialization**. When `AutoModel.from_pretrained()` is called, it does:

```
1. Call get_init_context() → returns torch.device("meta") context
2. Wrap model __init__() inside that context
   → ALL tensors created during __init__ are "meta" tensors (no real memory)
3. Call _load_pretrained_model() → load safetensors weights into real tensors
4. Call _finalize_load_state_dict()
   → Call _move_missing_keys_from_meta_to_device()
   → Any parameter/buffer still on meta device gets materialized to CPU/GPU
   → BUT materialized with UNINITIALIZED MEMORY (garbage values)
5. Return model
```

**Key insight**: Non-persistent buffers (`persistent=False` in `register_buffer`) are **NOT saved** in safetensors files, so they are NEVER loaded from checkpoint. They stay as meta tensors until step 4, where they get materialized with **garbage values**.

---

## Issue #1: Meta Tensor Crash on Init

### Symptom
```
RuntimeError: Tensor.item() cannot be called on meta tensors
```
Crash at `model.py` line 51 during vocoder initialization.

### Root Cause
Transformers 5.0 wraps `__init__` in `torch.device("meta")` context. The vocoder's internal initialization code (Vocos model) calls `.item()` on tensors that are now meta tensors (no data).

### Fix
Wrapped vocoder and ema_model creation in `with torch.device('cpu'):` context to override the meta device context:

```python
# BEFORE
self.vocoder = torch.compile(load_vocoder(vocoder_name="vocos", is_local=False, device=str(device)))

# AFTER
with torch.device('cpu'):
    self.vocoder = torch.compile(load_vocoder(vocoder_name="vocos", is_local=False, device='cpu'), backend="eager")
```

Same wrapping applied for `self.ema_model = load_model(...)`.

### Location
Lines 55–57 (vocoder) and lines 68–75 (ema_model) in final `model.py`.

### Why It Works
`with torch.device('cpu'):` overrides any outer device context. Tensors are created on real CPU memory, so `.item()` and other operations work normally during init.

---

## Issue #2: Missing `all_tied_weights_keys` API

### Symptom
```
AttributeError: 'INF5Model' object has no attribute 'all_tied_weights_keys'
```

### Root Cause
Transformers 5.0.0 requires all `PreTrainedModel` subclasses to have:
1. A class attribute `_tied_weights_keys` (list of tied weight key names)
2. A property `all_tied_weights_keys` (returns dict of tied weights)

The original model didn't define either.

### Fix
Added both to the `INF5Model` class:

```python
class INF5Model(PreTrainedModel):
    config_class = INF5Config
    _tied_weights_keys = []  # No tied weights in this model

    @property
    def all_tied_weights_keys(self):
        """Compatibility property for transformers 5.0.0"""
        return {}
```

### Location
Lines 37–42 in final `model.py`.

### Why It Works
IndicF5 doesn't share any weight tensors between layers, so empty list/dict is correct. This satisfies the API contract without changing model behavior.

---

## Issue #3: Weight Loading Code Was Commented Out

### Symptom
Model loaded without errors but generated **complete gibberish** — random, unrelated speech.

### Root Cause
During earlier debugging attempts, the weight loading lines had been commented out:
```python
# safetensors_path = hf_hub_download(...)
# state_dict = load_file(...)
# self.ema_model.load_state_dict(state_dict, strict=False)
```
Without weights, the model used random initialization → random output.

### Fix
Uncommented all three lines to restore weight downloading and loading.

### Location
Lines 60–62 in final `model.py`.

---

## Issue #4: Weight Loading Order — Compile Before Load

### Symptom
Weights were being loaded, but model output was still wrong/garbled.

### Root Cause
The code was structured as:
```python
self.ema_model = load_model(...)         # 1. Create model
self.ema_model = torch.compile(...)      # 2. Compile FIRST
self.ema_model.load_state_dict(...)      # 3. Load weights SECOND ← WRONG
```
`torch.compile()` wraps the model in a compilation layer. Loading weights into the compiled wrapper doesn't properly reach the underlying parameters.

### Fix
Reordered to: **create → load weights → compile**:
```python
self.ema_model = load_model(...)                        # 1. Create
self.ema_model.load_state_dict(ema_state_dict, ...)     # 2. Load weights FIRST
self.ema_model = torch.compile(self.ema_model, ...)     # 3. Compile LAST
```

### Location
Lines 98–115 in final `model.py`.

### Why It Works
Loading into the bare (uncompiled) model ensures weights populate the actual `nn.Parameter` objects. `torch.compile` is then applied on top of a fully-loaded model.

---

## Issue #5: Weight Key Prefix Mismatch (`ema_model._orig_mod.`)

### Symptom
```
Weight loading - Missing keys: 364, Unexpected keys: 447
Missing keys sample: ['transformer.time_embed.time_mlp.0.weight', ...]
Unexpected keys sample: ['ema_model._orig_mod.transformer.input_embed.conv_pos_embed.conv1d.0.bias', ...]
```

### Root Cause
The safetensors checkpoint was saved from a model that was:
1. Wrapped in EMA container → keys prefixed with `ema_model.`
2. Then compiled with `torch.compile()` → keys prefixed with `_orig_mod.`

Result: saved keys look like `ema_model._orig_mod.transformer.xxx`  
But `load_state_dict` expects just `transformer.xxx`.

### Fix
Strip the prefix when building the state dict:
```python
for key, value in state_dict.items():
    if key.startswith("ema_model._orig_mod."):
        new_key = key.replace("ema_model._orig_mod.", "")
        ema_state_dict[new_key] = value
    elif key.startswith("ema_model."):
        new_key = key.replace("ema_model.", "")
        ema_state_dict[new_key] = value
```

### Location
Lines 82–89 in final `model.py`.

### Key Transformation Example
```
"ema_model._orig_mod.transformer.time_embed.time_mlp.0.weight"
  → "transformer.time_embed.time_mlp.0.weight"
```

---

## Issue #6: Vocoder Weights Mixed Into EMA Model

### Symptom
After fixing Issue #5:
```
Weight loading - Missing keys: 0, Unexpected keys: 83
Unexpected keys sample: ['vocoder._orig_mod.backbone.convnext.0.dwconv.bias', ...]
```

### Root Cause
The safetensors file contains **both** ema_model (364 keys) and vocoder (83 keys) weights. All were being loaded into `self.ema_model`, which rejected the vocoder keys as "unexpected".

### Fix
Separate the state dict into two dictionaries and load each into the correct model:

```python
ema_state_dict = {}
vocoder_state_dict = {}

for key, value in state_dict.items():
    if key.startswith("ema_model._orig_mod."):
        ema_state_dict[key.replace("ema_model._orig_mod.", "")] = value
    elif key.startswith("vocoder._orig_mod."):
        vocoder_state_dict[key.replace("vocoder._orig_mod.", "")] = value
    # ... (also handles keys without _orig_mod.)

# Load into respective models
self.ema_model.load_state_dict(ema_state_dict, strict=False)
self.vocoder._orig_mod.load_state_dict(vocoder_state_dict, strict=False)
```

### Location
Lines 79–110 in final `model.py`.

### Weight Flow
```
safetensors file (447 keys total)
    ↓ separate & strip prefixes
    ├── ema_state_dict (364 keys) → self.ema_model
    └── vocoder_state_dict (83 keys) → self.vocoder._orig_mod
```

---

## Issue #7: Model Reads Only Part of Input Text (Words Skipped)

This was the **hardest bug** — the model loaded, ran inference, produced audio, but **skipped words**. It took multiple sub-iterations to fully diagnose and fix.

### Symptom
Input: `"प्रारंभिक अंकुर छेदक"` (3 words)  
Output audio: `"प्रारंभिक छेदक"` (only 2 words — middle word `"अंकुर"` skipped)

The model consistently dropped or jumbled words from the input text.

### Root Cause (Final)
Three **non-persistent buffers** were corrupted by transformers 5.0's meta device initialization. The most critical one — `freqs_cis` (text positional embeddings) — had garbage values instead of cos/sin rotary embeddings. Without correct positional information, the model couldn't properly encode word positions in text, causing it to skip or jumble words.

This issue was decomposed into 6 sub-issues (7a–7f) during debugging:

---

### Issue #7a: torch.compile Backend Breaks ODE Solver

#### Symptom
Model produced garbled/partial text output even with correct weights loaded.

#### Root Cause
The default `torch.compile()` uses the `inductor` backend, which applies aggressive graph optimizations. The IndicF5 model uses a **CFM (Conditional Flow Matching)** architecture with an **ODE solver** (`torchdiffeq` euler method, 32 steps). The inductor backend's graph tracing/optimization interfered with the ODE solver's iterative loop, causing incorrect flow trajectories → partial/jumbled speech.

#### Fix
Changed `torch.compile()` to use the `eager` backend:

```python
# BEFORE'
self.ema_model = torch.compile(self.ema_model)
self.vocoder = torch.compile(load_vocoder(...))

# AFTER  
self.ema_model = torch.compile(self.ema_model, backend="eager")
self.vocoder = torch.compile(load_vocoder(...), backend="eager")
```

#### Location
Lines 57 and 115 in final `model.py`.

#### Why `backend="eager"` Works
- `backend="eager"` wraps the model in `torch.compile`'s structure (keeping the `_orig_mod` attribute that the saved checkpoint expects) but does **NOT** apply any graph optimization
- This preserves compatibility with the saved weight key structure (`_orig_mod.*` prefix) without breaking the ODE solver
- The ODE solver runs normally since no graph tracing/fusion is applied
- Also added `torch._dynamo.config.suppress_errors = True` as a safety net (line 50)

#### Also Added
```python
torch._dynamo.config.suppress_errors = True     # Line 50 — fallback to eager on any dynamo error
torch.backends.cudnn.deterministic = True        # Line 51 — reproducible results  
torch.backends.cudnn.benchmark = False           # Line 52 — avoid non-deterministic algorithms
```

---

### Issue #7b: Non-Persistent Buffers Corrupted by Meta Device Init

This is the **core root cause** of the word-skipping problem.

#### Symptom
Even with `backend="eager"`, the model still skipped words. Debugging revealed the text positional embeddings (`freqs_cis`) contained garbage values like `5.5573e+12` instead of `cos(0) = 1.0`.

#### Root Cause — Deep Dive

The IndicF5 model registers three **non-persistent buffers** (`persistent=False`):

| Buffer | Location | Purpose | Expected Values |
|--------|----------|---------|-----------------|
| `freqs_cis` | `transformer.text_embed.freqs_cis` | **Text positional embeddings** (cos/sin rotary) | Shape `[4096, 512]`, first value = `cos(0) = 1.0` |
| `dummy` | `mel_spec.dummy` | Device tracker for mel spectrogram | Scalar `0` |
| `inv_freq` | `transformer.rotary_embed.inv_freq` | Rotary embedding inverse frequencies | Shape `[32]`, first value = `1.0` |

**Why they're non-persistent**: These buffers are computed from formulas (not learned), so model authors chose `persistent=False` to exclude them from checkpoints. In normal PyTorch, they get computed once in `__init__` and stay correct.

**The transformers 5.0 problem**:

```
Step 1: __init__ runs inside torch.device("meta") context
   → freqs_cis is registered as meta tensor (no data)
   → BUT with torch.device('cpu') context override, it gets computed correctly on CPU
   
Step 2: from_pretrained loads safetensors weights
   → persistent buffers and parameters get correct values
   → non-persistent buffers are NOT in safetensors → SKIPPED
   
Step 3: _move_missing_keys_from_meta_to_device() runs
   → Finds non-persistent buffers that were "missing" from checkpoint
   → Materializes them from meta → CPU with UNINITIALIZED MEMORY
   → freqs_cis now contains GARBAGE (random floats like 5.5573e+12)
   → OVERWRITES any correct values computed during __init__
```

**Why `freqs_cis` corruption causes word skipping**:

`freqs_cis` is the **rotary positional embedding** for text tokens. In the DiT model's `TextEmbedding.forward()`:

```python
# In dit.py - TextEmbedding.forward()
text_pos_embed = self.freqs_cis[pos_idx]  # Look up positional embeddings
text = self.text_embed(text) + text_pos_embed  # Add position info to text
```

With garbage positional embeddings, the model can't distinguish word positions. Token at position 0 might get the same "position signal" as token at position 5, causing the attention mechanism to confuse/merge/skip words.

#### Verification
Ran comparison script (`verify_fix2.py`) that loaded the model two ways:
1. Direct PyTorch load (correct values)
2. Transformers `from_pretrained` load (corrupted values)

Results before fix:
```
freqs_cis[0,0]: transformers=5.5573e+12, direct=1.0000  ← GARBAGE
mel_spec.dummy: transformers=252439605, direct=0          ← GARBAGE
inv_freq[0]: transformers=1.0000, direct=1.0000           ← OK (got lucky)
```

---

### Issue #7c: Buffer Recomputation in `__init__` Fails — Meta Tensor Error

#### Symptom
First attempt to fix 7b by adding `_recompute_buffers()` call directly in `__init__`:
```
NotImplementedError: Cannot copy out of meta tensor; no data!
```

#### Root Cause
Even with `with torch.device('cpu'):` wrapping the model creation, when `_recompute_buffers()` tried to call `.to(device)` on the recomputed tensors, it hit remaining meta tensors in the model's parameter graph. The `torch.device("meta")` context from transformers was still partially active during `__init__`.

#### Fix Attempt
Removed `.to(device)` calls from `_recompute_buffers()` and assigned CPU tensors directly:

```python
# BEFORE (failed)
text_embed.freqs_cis = freqs_cis.to(meta_device)

# AFTER
text_embed.freqs_cis.data.copy_(freqs_cis)  # In-place copy, no device transfer
```

#### Result
Fixed the meta tensor error, but led to Issue #7d.

---

### Issue #7d: Print Statement Crash on Meta Tensor `.item()`

#### Symptom
```
TypeError: unsupported format string passed to Tensor.__format__
```
Crash in the debug print statement inside `_recompute_buffers()`.

#### Root Cause
The print statement tried to format a tensor value with `:.4f`:
```python
print(f"... first_val={freqs_cis[0,0]:.4f}")
```
Under certain conditions (meta device context leakage), the tensor's `__format__` method failed because the tensor was still on meta device.

#### Fix
Added `.item()` call before formatting:

```python
# BEFORE (failed)
print(f"first_val={freqs_cis[0,0]:.4f}")

# AFTER (works)
print(f"first_val={freqs_cis[0,0].item():.4f}")
```

#### Location
Line 150 in final `model.py`.

#### Why It Works
`.item()` converts a single-element tensor to a Python scalar. Python scalars always support `:.4f` formatting. This also serves as a sanity check — if the tensor is still meta, `.item()` will raise a clear error immediately rather than a confusing format error.

---

### Issue #7e: Transformers Overwrites Buffers After `__init__` Returns

#### Symptom
`_recompute_buffers()` printed correct values during `__init__`:
```
Recomputed freqs_cis: shape=torch.Size([4096, 512]), first_val=1.0000
```
But verification script showed buffers were STILL garbage after `from_pretrained` returned:
```
freqs_cis[0,0] = 5.5573e+12  ← Still garbage!
```

#### Root Cause — The Critical Discovery

This is the **key insight** that took multiple iterations to discover:

Transformers 5.0's `from_pretrained()` execution order is:

```
1. __init__()                              ← our _recompute_buffers() runs here ✓
2. _load_pretrained_model()                ← loads safetensors weights
3. _finalize_load_state_dict()
4. _move_missing_keys_from_meta_to_device() ← OVERWRITES our buffers! ✗
5. return model
```

Step 4 finds that non-persistent buffers aren't in the checkpoint's key list, considers them "missing from meta device", and **materializes them with garbage values** — wiping out the correct values we computed in step 1.

**There is NO way to fix this from inside `__init__`** because transformers always runs step 4 after `__init__` returns.

#### Fix Approach
This realization led to the final solution: **lazy initialization** (Issue #7f).

---

### Issue #7f: Lazy Buffer Recomputation — The Working Fix

#### Solution
Instead of recomputing buffers during `__init__` (where they get overwritten), set a flag and defer recomputation to the **first `forward()` call** — which happens AFTER `from_pretrained` has fully completed all its post-processing.

#### Implementation — Three Parts

**Part 1: Set flag in `__init__`** (line 125)

```python
# At the end of __init__:
# Flag for lazy buffer recomputation (see _recompute_buffers).
# We cannot recompute here because transformers 5.0 materializes
# meta tensors AFTER __init__ returns, overwriting our values.
self._buffers_need_recompute = True
```

**Part 2: `_recompute_buffers()` method** (lines 127–169)

```python
def _recompute_buffers(self):
    """Recompute non-persistent buffers that were corrupted by
    transformers 5.0's meta device initialization.
    
    transformers 5.0 wraps __init__ in torch.device('meta') context,
    then materializes meta tensors with uninitialized (garbage) values.
    Non-persistent buffers (not in safetensors) never get correct values.
    This method must be called AFTER from_pretrained completes."""
    from f5_tts.model.modules import precompute_freqs_cis
    
    # Get the underlying model (unwrap torch.compile if needed)
    ema = self.ema_model._orig_mod if hasattr(self.ema_model, '_orig_mod') else self.ema_model
    
    # --- Buffer 1: freqs_cis (text positional embeddings) ---
    if hasattr(ema, 'transformer') and hasattr(ema.transformer, 'text_embed'):
        text_embed = ema.transformer.text_embed
        if hasattr(text_embed, 'extra_modeling') and text_embed.extra_modeling:
            text_dim = text_embed.text_embed.embedding_dim
            max_pos = text_embed.precompute_max_pos
            freqs_cis = precompute_freqs_cis(text_dim, max_pos)
            # Check if corrupted: first value should be cos(0) = 1.0
            if text_embed.freqs_cis.is_meta or abs(text_embed.freqs_cis[0, 0].item() - 1.0) > 0.01:
                text_embed.freqs_cis.data.copy_(freqs_cis)
                print(f"Recomputed freqs_cis: shape={freqs_cis.shape}, first_val={freqs_cis[0,0].item():.4f}")
    
    # --- Buffer 2: mel_spec.dummy (device tracker) ---
    if hasattr(ema, 'mel_spec') and hasattr(ema.mel_spec, 'dummy'):
        if ema.mel_spec.dummy.is_meta or ema.mel_spec.dummy.item() != 0:
            ema.mel_spec.dummy.data.fill_(0)
            print("Recomputed mel_spec.dummy to 0")
        
    # --- Buffer 3: rotary_embed.inv_freq ---
    if hasattr(ema, 'transformer') and hasattr(ema.transformer, 'rotary_embed'):
        rot = ema.transformer.rotary_embed
        if hasattr(rot, 'inv_freq'):
            dim = rot.inv_freq.shape[0] * 2
            if rot.inv_freq.is_meta or rot.inv_freq[0].abs() > 10:
                theta = 10000.0
                inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
                rot.inv_freq.data.copy_(inv_freq)
                print(f"Recomputed rotary inv_freq: shape={inv_freq.shape}")
    
    self._buffers_need_recompute = False
```

**Part 3: Lazy check in `forward()`** (lines 190–192)

```python
def forward(self, text: str, ref_audio_path: str, ref_text: str):
    # Lazy recomputation of non-persistent buffers corrupted by transformers 5.0
    if getattr(self, "_buffers_need_recompute", False):
        self._recompute_buffers()
    
    # ... rest of forward ...
```

#### Why `.data.copy_()` Instead of Direct Assignment

```python
# This would NOT work:
text_embed.freqs_cis = precompute_freqs_cis(...)
# → Creates a NEW tensor, but the old tensor is what's registered as the buffer.
#   The module still references the old (garbage) tensor.

# This DOES work:
text_embed.freqs_cis.data.copy_(freqs_cis)
# → Modifies the EXISTING tensor's data in-place.
#   The module's buffer reference stays valid.
```

`.data.copy_()` is an **in-place operation** that overwrites the tensor's underlying data storage without changing the tensor object's identity. This is critical because `nn.Module` holds a reference to the original tensor object — replacing it with a new tensor would leave the module pointing at the old garbage tensor.

#### Corruption Detection Logic

Each buffer has a specific check to detect corruption:

| Buffer | Detection | Rationale |
|--------|-----------|-----------|
| `freqs_cis` | `is_meta or abs(val[0,0] - 1.0) > 0.01` | First value is `cos(0) = 1.0`; garbage values are typically huge (e.g., `5.5e+12`) |
| `dummy` | `is_meta or val.item() != 0` | Should always be `0`; garbage is random int (e.g., `252439605`) |
| `inv_freq` | `is_meta or val[0].abs() > 10` | First value is `1.0`; garbage values are typically large |

The `is_meta` check handles the case where the tensor is still on the meta device (hasn't been materialized at all).

#### Verification Results

After implementing lazy init, `verify_fix2.py` confirmed:
```
=== Comparing buffers ===
freqs_cis[0,0]: transformers=1.0000, direct=1.0000  ✓
mel_spec.dummy: transformers=0, direct=0              ✓  
inv_freq[0]: transformers=1.0000, direct=1.0000       ✓

ALL BUFFERS MATCH! Fix is working correctly.
```

#### End-to-End Test
Input: `"प्रारंभिक अंकुर छेदक"` (3 words)  
Output audio: All 3 words spoken correctly ✓

---

## Issue #8: Gradio Microphone Input Not Working

### Symptom
The "Reference Prompt Audio" input in the Gradio UI only showed an **upload button**. There was no option to **record audio from the microphone** in real-time. Users had to save a `.wav` file first and then upload it.

### Root Cause
In **Gradio 6.x** (the app uses Gradio 6.5.1), the `gr.Audio` component changed its default behavior:

```python
# Gradio 3.x / 4.x — both mic and upload enabled by default
gr.Audio(type="numpy", label="Reference Prompt Audio")  # ← mic worked!

# Gradio 6.x — only upload enabled by default
gr.Audio(type="numpy", label="Reference Prompt Audio")  # ← NO mic button!
```

In Gradio 6.x, the `sources` parameter defaults to `["upload"]` only. The microphone source must be **explicitly enabled**.

### Fix

**File**: `/home/zrini/IndicF5/app.py`

```python
# BEFORE
ref_audio_input = gr.Audio(type="numpy", label="Reference Prompt Audio")

# AFTER
ref_audio_input = gr.Audio(type="numpy", label="Reference Prompt Audio", sources=["microphone", "upload"])
```

### Location
Line ~143 in `app.py` (inside the `gr.Blocks` layout).

### Why It Works
Setting `sources=["microphone", "upload"]` tells Gradio to render **both** input options:
- **Microphone tab**: Record audio directly from browser (requires HTTPS or localhost)
- **Upload tab**: Upload a `.wav`/`.mp3`/etc. file from disk

The component shows tabs or toggle buttons to switch between the two input modes.

### Note
Microphone recording in-browser requires either:
- Running on `localhost` (local dev)
- Running over **HTTPS** (production/Spaces)

Plain HTTP (non-localhost) will not grant microphone permissions due to browser security policies.

---

## Final model.py State

The complete modified file with all fixes applied (line numbers reference the final version):

```
Lines 1–22:   Imports (unchanged)
Lines 24–33:  INF5Config class (unchanged)
Lines 35–42:  Class attributes + API compatibility (Issues #2)
Lines 45–52:  __init__ start + dynamo/cudnn config (Issue #7a)
Lines 55–57:  Vocoder init with torch.device('cpu') + backend="eager" (Issues #1, #7a)
Lines 60–62:  Download + load safetensors weights (Issue #3)
Lines 65–75:  Download vocab + create ema_model with torch.device('cpu') (Issue #1)
Lines 78–96:  Separate ema/vocoder weights + strip prefixes (Issues #5, #6)
Lines 98–110: Load weights into respective models (Issues #4, #6)
Lines 112–115: Compile ema_model AFTER weight loading with backend="eager" (Issues #4, #7a)
Lines 122–125: Set lazy recompute flag (Issue #7f)
Lines 127–169: _recompute_buffers() method (Issues #7b–#7f)
Lines 172–175: device property
Lines 177–238: forward() with lazy buffer check at top (Issue #7f)
```

---

## Summary Table

| # | File | Problem | Symptom | Root Cause | Fix | Lines |
|---|------|---------|---------|------------|-----|-------|
| 1 | model.py | Meta tensor crash | `RuntimeError: Tensor.item() cannot be called on meta tensors` | Transformers 5.0 creates all tensors on meta device during `__init__` | Wrap init in `with torch.device('cpu'):` | 55, 68 |
| 2 | model.py | Missing API attribute | `AttributeError: 'INF5Model' has no attribute 'all_tied_weights_keys'` | Transformers 5.0 requires new API property | Add `_tied_weights_keys = []` and `all_tied_weights_keys` property | 37–42 |
| 3 | model.py | Weights not loading | Complete gibberish output | Weight loading code was commented out | Uncomment weight download/load lines | 60–62 |
| 4 | model.py | Wrong load order | Garbled output despite loading | `torch.compile()` applied BEFORE `load_state_dict()` | Reorder: load weights first, then compile | 98–115 |
| 5 | model.py | Key prefix mismatch | `Missing keys: 364, Unexpected keys: 447` | Saved keys have `ema_model._orig_mod.` prefix | Strip prefix during loading | 82–89 |
| 6 | model.py | Mixed model weights | `Unexpected keys: 83` (vocoder keys in ema_model) | Single safetensors has both ema + vocoder weights | Separate into two state dicts, load each into correct model | 79–110 |
| 7a | model.py | ODE solver broken | Partial/jumbled text, words in wrong order | `torch.compile` inductor backend breaks ODE solver iteration | Use `backend="eager"` | 57, 115 |
| 7b | model.py | Corrupted positional embeddings | Words skipped (e.g., 3 words in → 2 words out) | Non-persistent buffers get garbage values from meta→CPU materialization | Recompute `freqs_cis`, `dummy`, `inv_freq` with correct formulas | 127–169 |
| 7c | model.py | Meta tensor copy error | `NotImplementedError: Cannot copy out of meta tensor` | Tried `.to(device)` on recomputed tensors during init | Use `.data.copy_()` for in-place modification | 149, 155, 166 |
| 7d | model.py | Print format crash | `TypeError: unsupported format string passed to Tensor.__format__` | `f"{tensor:.4f}"` fails on meta device | Add `.item()` before formatting | 150 |
| 7e | model.py | Buffers overwritten after init | Correct values during `__init__` → garbage after `from_pretrained` returns | `_move_missing_keys_from_meta_to_device()` runs AFTER `__init__`, re-materializes buffers with garbage | Cannot fix from inside `__init__` — need lazy init | — |
| 7f | model.py | **Final fix**: Lazy recomputation | All words now spoken correctly ✓ | Defer buffer fix to first `forward()` call (after `from_pretrained` fully completes) | Set flag in `__init__`, check+recompute in `forward()` | 125, 191–192 |
| 8 | app.py | No microphone input | Only file upload shown, no record button | Gradio 6.x defaults `sources` to `["upload"]` only | Add `sources=["microphone", "upload"]` to `gr.Audio` | ~143 |

---

## Files Modified — What To Push

### 1. `model.py` (backend — in HuggingFace cache, NOT in your repo)
```
~/.cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5/
  b82d286220e3070e171f4ef4b4bd047b9a447c9a/model.py
```
This is the **trust_remote_code** model file. To share fixes with others, you need to either:
- **Fork**: Push to your own HF model repo (e.g., `your-username/IndicF5`)
- **PR**: Open a pull request on the original `ai4bharat/IndicF5` repo

### 2. `app.py` (frontend — in your workspace)
```
/home/zrini/IndicF5/app.py
```
This is in your git repo and can be pushed normally with `git push`.

### 3. This guide
```
/home/zrini/IndicF5/INDICF5_TRANSFORMERS5_MIGRATION_GUIDE.md
```
Documentation file — push alongside `app.py`.

---

## Key Technical Concepts

### Non-Persistent Buffers
Buffers registered with `persistent=False` are part of the model's state but **not saved** to checkpoints. They're meant to be computed from formulas (not learned). Transformers 5.0 doesn't know their correct values and fills them with garbage.

### Meta Tensors
Virtual tensors on PyTorch's `"meta"` device with shape/dtype info but **no data**. Used by transformers 5.0 for memory-efficient init. Operations that need actual values (`.item()`, arithmetic) fail on meta tensors.

### `torch.compile` and `_orig_mod`
When you call `torch.compile(model)`, PyTorch stores the original model as `model._orig_mod`. This is why saved checkpoints have the `_orig_mod.` prefix in their weight keys. Using `backend="eager"` preserves this structure without applying optimization.

### CFM + ODE Solver
IndicF5 uses Conditional Flow Matching with an euler ODE solver (32 steps via `torchdiffeq`). The solver iteratively integrates a velocity field — graph optimization can break this iterative process.

### Rotary Positional Embeddings (`freqs_cis`)
Precomputed cos/sin values encoding position information for text tokens. Formula: `freqs_cis[pos, dim] = cos(pos * theta^(-dim/D))` where `theta=10000`. Without correct positional embeddings, the transformer can't distinguish token positions → word skipping.

---

**Total Issues Fixed**: 13 (6 major + 6 sub-issues for Issue #7 + 1 Gradio frontend fix)  
**Files Modified**: 2 (`model.py` in HuggingFace cache + `app.py` in workspace)  
**Final Status**: ✅ All issues resolved — model produces correct speech with all input words, mic recording works
