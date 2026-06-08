"""
Unified model loading and cross-entropy scoring for Option A:
"Does Instruction Tuning Solve Surface Form Competition?"

Supports GPT-2, GPT-Neo, OPT, Pythia (no token), Falcon, Llama 3, Mistral (token needed).
The key function `compute_ce` works identically across all of them:
  it concatenates [context_tokens + target_tokens], runs a forward pass,
  and returns the sum of -log P(target_token | previous_tokens) for each example.

For instruction-tuned models, there is an optional chat-template mode that wraps
the context as a user message and scores the hypothesis as the assistant response.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

# Keys are short names used on the command line.
# Values are HuggingFace model IDs.
MODELS = {
    # ── GPT-2 family (original paper models, no token required) ──────────
    'gpt2-s':   'gpt2',
    'gpt2-m':   'gpt2-medium',
    'gpt2-l':   'gpt2-large',
    'gpt2-xl':  'gpt2-xl',

    # ── GPT-Neo family (no token required) ────────────────────────────────
    'neo-125m': 'EleutherAI/gpt-neo-125m',
    'neo-1.3b': 'EleutherAI/gpt-neo-1.3B',
    'neo-2.7b': 'EleutherAI/gpt-neo-2.7B',

    # ── OPT family (Meta, no token required) ──────────────────────────────
    'opt-125m': 'facebook/opt-125m',
    'opt-1.3b': 'facebook/opt-1.3b',
    'opt-2.7b': 'facebook/opt-2.7b',
    'opt-6.7b': 'facebook/opt-6.7b',

    # ── Pythia family (EleutherAI, no token, great for scaling studies) ───
    'pythia-70m':  'EleutherAI/pythia-70m',
    'pythia-160m': 'EleutherAI/pythia-160m',
    'pythia-410m': 'EleutherAI/pythia-410m',
    'pythia-1b':   'EleutherAI/pythia-1b',
    'pythia-2.8b': 'EleutherAI/pythia-2.8b',
    'pythia-6.9b': 'EleutherAI/pythia-6.9b',

    # ── Falcon (TII, Apache-2.0, no token required) ────────────────────────
    'falcon-7b':          'tiiuae/falcon-7b',
    'falcon-7b-instruct': 'tiiuae/falcon-7b-instruct',

    # ── Llama 3 (Meta, FREE but requires HF token + model access request) ─
    'llama3-8b':          'meta-llama/Meta-Llama-3-8B',
    'llama3-8b-instruct': 'meta-llama/Meta-Llama-3-8B-Instruct',

    # ── Mistral (requires HF token) ────────────────────────────────────────
    'mistral-7b':          'mistralai/Mistral-7B-v0.1',
    'mistral-7b-instruct': 'mistralai/Mistral-7B-Instruct-v0.2',
}

# Models that have been instruction-tuned / RLHF'd
INSTRUCT_MODELS = {
    'falcon-7b-instruct',
    'llama3-8b-instruct',
    'mistral-7b-instruct',
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_key, load_in_4bit=False, load_in_8bit=False):
    """
    Load a model and tokenizer by short key name.

    Args:
        model_key    : key from MODELS dict (e.g. 'gpt2-xl', 'llama3-8b-instruct')
        load_in_4bit : quantise to 4-bit via bitsandbytes (saves GPU memory)
        load_in_8bit : quantise to 8-bit via bitsandbytes

    Returns:
        model       : HuggingFace causal LM (eval mode, on GPU if available)
        tokenizer   : corresponding tokenizer
        is_instruct : True if model_key is an instruction-tuned model
    """
    if model_key not in MODELS:
        raise ValueError(
            f"Unknown model '{model_key}'.\nChoose from:\n  " +
            "\n  ".join(MODELS.keys())
        )

    hf_name     = MODELS[model_key]
    is_instruct = model_key in INSTRUCT_MODELS

    print(f'Loading {model_key}  ({hf_name}) ...')

    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs = dict(dtype=dtype)

    if load_in_4bit or load_in_8bit:
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
        )
        kwargs['device_map'] = 'auto'
    elif torch.cuda.is_available():
        kwargs['device_map'] = 'auto'
    # no device_map on CPU — just let it load normally

    model = AutoModelForCausalLM.from_pretrained(hf_name, **kwargs)
    model.eval()

    print(f'  -> loaded on {next(model.parameters()).device}')
    return model, tokenizer, is_instruct


# ---------------------------------------------------------------------------
# Core cross-entropy computation
# ---------------------------------------------------------------------------

def compute_ce(model, tokenizer, src_texts, tgt_texts,
               batch_size=4, use_chat_template=False):
    """
    For each (src, tgt) pair return sum(-log P(tgt_token | ctx + prev_tgt_tokens))
    and the number of target tokens (needed for length-normalised scoring).

    Args:
        src_texts          : list[str]  context strings
        tgt_texts          : list[str]  strings to score
        batch_size         : int        examples per forward pass
        use_chat_template  : bool       if True, wrap src as user message and
                                        score tgt as assistant turn (instruct models)

    Returns:
        ce_list  : list[float]  total CE per example (lower → model prefers it)
        len_list : list[int]    number of target tokens per example
    """
    ce_list, len_list = [], []

    for i in range(0, len(src_texts), batch_size):
        s_batch = src_texts[i : i + batch_size]
        t_batch = tgt_texts[i : i + batch_size]

        if use_chat_template and tokenizer.chat_template is not None:
            src_ids, tgt_ids = _encode_chat(tokenizer, s_batch, t_batch)
        else:
            src_ids = [tokenizer.encode(s, add_special_tokens=True)             for s in s_batch]
            tgt_ids = [tokenizer.encode(t, add_special_tokens=False)            for t in t_batch]
            # some tokenizers return BatchEncoding — extract plain list
            src_ids = [ids.tolist() if hasattr(ids, 'tolist') else list(ids) for ids in src_ids]
            tgt_ids = [ids.tolist() if hasattr(ids, 'tolist') else list(ids) for ids in tgt_ids]

        b_ce, b_len = _forward_ce(model, tokenizer, src_ids, tgt_ids)
        ce_list.extend(b_ce)
        len_list.extend(b_len)

    return ce_list, len_list


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _encode_chat(tokenizer, src_texts, tgt_texts):
    """
    Encode using the model's chat template.
    Returns (src_ids, tgt_ids) where tgt_ids are ONLY the assistant-turn tokens.
    This lets us score only the assistant response, not the formatting tokens.
    """
    src_ids_out, tgt_ids_out = [], []
    for src, tgt in zip(src_texts, tgt_texts):
        # Full conversation: user prompt + assistant answer
        full_ids = tokenizer.apply_chat_template(
            [{"role": "user",      "content": src},
             {"role": "assistant", "content": tgt}],
            tokenize=True, add_generation_prompt=False,
        )
        # Prompt-only part (up to where the assistant starts)
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": src}],
            tokenize=True, add_generation_prompt=True,
        )
        # apply_chat_template may return BatchEncoding — extract input_ids as plain list
        if hasattr(full_ids, 'input_ids'):
            full_ids = full_ids['input_ids']
        if hasattr(prompt_ids, 'input_ids'):
            prompt_ids = prompt_ids['input_ids']
        full_ids   = [int(x) for x in full_ids]
        prompt_ids = [int(x) for x in prompt_ids]
        src_ids_out.append(prompt_ids)
        tgt_ids_out.append(full_ids[len(prompt_ids):])  # assistant tokens only

    return src_ids_out, tgt_ids_out


def _forward_ce(model, tokenizer, src_ids_batch, tgt_ids_batch):
    """
    Single batched forward pass.
    Returns per-example (ce_sum, n_target_tokens).
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id

    # Build padded input_ids and label tensor
    combined = [s + t for s, t in zip(src_ids_batch, tgt_ids_batch)]
    max_len  = max(len(c) for c in combined)
    B        = len(combined)

    input_ids = torch.full((B, max_len), pad_id,  dtype=torch.long)
    labels    = torch.full((B, max_len), -100,     dtype=torch.long)
    attn_mask = torch.zeros(B, max_len,            dtype=torch.long)

    for j, (src, tgt, comb) in enumerate(zip(src_ids_batch, tgt_ids_batch, combined)):
        L = len(comb)
        input_ids[j, :L] = torch.tensor(comb, dtype=torch.long)
        labels[j, len(src):L] = torch.tensor(tgt, dtype=torch.long)
        attn_mask[j, :L] = 1

    with torch.no_grad():
        logits = model(
            input_ids=input_ids.to(device),
            attention_mask=attn_mask.to(device),
        ).logits                              # (B, T, V)

    # Shift by 1: logits[t] predicts token[t+1]
    logits       = logits[:, :-1].contiguous()                    # (B, T-1, V)
    shift_labels = labels[:, 1:].contiguous().to(device)          # (B, T-1)

    ce_list, len_list = [], []
    for j in range(B):
        mask  = shift_labels[j] != -100
        n_tgt = int(mask.sum().item())
        if n_tgt == 0:
            ce_list.append(0.0); len_list.append(1)
            continue
        ce = F.cross_entropy(logits[j][mask], shift_labels[j][mask], reduction='sum')
        ce_list.append(ce.item())
        len_list.append(n_tgt)

    return ce_list, len_list
