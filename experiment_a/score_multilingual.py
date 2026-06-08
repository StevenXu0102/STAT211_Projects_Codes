"""
score_multilingual.py — Multilingual surface form competition experiment.

RESEARCH QUESTION:
    Does surface form competition exist equally across languages?
    Does DCPMI help more in morphologically rich languages (where surface
    forms vary more) than in analytic languages (where they vary less)?

APPROACH:
    Use XCOPA — a multilingual version of COPA translated into 11 languages.
    Score each language with a multilingual LM (mGPT or BLOOM) using the
    same lm / tok_mean / pmi / dcpmi methods as the English experiments.

    Key comparison:
        DCPMI advantage = dcpmi_accuracy - lm_accuracy

    If DCPMI advantage is larger for morphologically rich languages (Turkish,
    Tamil, Finnish), surface form competition is stronger there — because more
    surface form variation means higher frequency bias between options.

DATASET:
    XCOPA (cambridgeltl/xcopa) — 11 languages, 500 examples each, freely available.
    Languages: et, ht, id, it, qu, sw, ta, th, tr, vi, zh
    (English COPA is the original, not included in XCOPA)

MODELS:
    mGPT  (sberbank-ai/mGPT)       — 1.3B params, supports 60+ languages
    BLOOM (bigscience/bloom-560m)  — 560M params, supports 46 languages

DOMAIN PREFIXES:
    COPA uses a bridge word (' so' for effect, ' because' for cause).
    We provide language-specific bridge words for each supported language.
    If a language has no defined bridge, we fall back to ' so'.

Usage:
    # Run all supported languages with mGPT
    python score_multilingual.py \\
        --model mgpt --languages et it tr id zh \\
        --n 500 --batch 4

    # Run specific language
    python score_multilingual.py \\
        --model mgpt --languages tr --n 500

    # Run with BLOOM
    python score_multilingual.py \\
        --model bloom-560m --languages it zh tr --n 500
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Language-specific bridge words for DCPMI domain prefix
# These correspond to 'so' (effect) and 'because' (cause) in each language.
# The correct bridge is chosen per-example based on the 'question' field.
# ---------------------------------------------------------------------------

BRIDGE_WORDS = {
    'en': {'effect': ' so',          'cause': ' because'},
    'et': {'effect': ' nii',         'cause': ' sest'},        # Estonian
    'ht': {'effect': ' donk',        'cause': ' paske'},       # Haitian Creole
    'id': {'effect': ' jadi',        'cause': ' karena'},      # Indonesian
    'it': {'effect': ' quindi',      'cause': ' perché'},      # Italian
    'qu': {'effect': ' chaymi',      'cause': ' chayrayku'},   # Quechua
    'sw': {'effect': ' kwa hivyo',   'cause': ' kwa sababu'},  # Swahili
    'ta': {'effect': ' எனவே',        'cause': ' ஏனென்றால்'},   # Tamil
    'th': {'effect': ' ดังนั้น',     'cause': ' เพราะ'},       # Thai
    'tr': {'effect': ' bu yüzden',   'cause': ' çünkü'},       # Turkish
    'vi': {'effect': ' vì vậy',      'cause': ' vì'},          # Vietnamese
    'zh': {'effect': ' 所以',         'cause': ' 因为'},         # Chinese
}

# Morphological richness ranking (approximate, for analysis)
# Agglutinative/inflected languages expected to show higher surface form variance
MORPHOLOGY_TYPE = {
    'et': 'agglutinative',   # Estonian — highly inflected
    'tr': 'agglutinative',   # Turkish — highly agglutinative
    'ta': 'agglutinative',   # Tamil — agglutinative
    'qu': 'agglutinative',   # Quechua — polysynthetic
    'sw': 'agglutinative',   # Swahili — agglutinative
    'it': 'fusional',        # Italian — fusional
    'ht': 'analytic',        # Haitian Creole — mostly analytic
    'id': 'analytic',        # Indonesian — analytic
    'vi': 'analytic',        # Vietnamese — analytic
    'th': 'analytic',        # Thai — analytic/isolating
    'zh': 'analytic',        # Chinese — analytic/isolating
}

# ---------------------------------------------------------------------------
# Model aliases
# ---------------------------------------------------------------------------

MODEL_ALIASES = {
    'mgpt':       'sberbank-ai/mGPT',
    'bloom-560m': 'bigscience/bloom-560m',
    'bloom-1b1':  'bigscience/bloom-1b1',
    'bloom-3b':   'bigscience/bloom-3b',
}


def load_model(model_key, load_in_4bit=False):
    hf_name = MODEL_ALIASES.get(model_key, model_key)
    print(f'Loading {hf_name} ...')
    kwargs = {'torch_dtype': torch.float16, 'device_map': 'auto'}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True)
        kwargs.pop('torch_dtype', None)
    model     = AutoModelForCausalLM.from_pretrained(hf_name, **kwargs).eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f'  -> loaded on {next(model.parameters()).device}')
    return model, tokenizer


# ---------------------------------------------------------------------------
# CE computation for a batch of (context, hypothesis) pairs
# ---------------------------------------------------------------------------

UNCOND_PREFIX = ':'   # same unconditional prefix as original paper


def compute_ce_batch(model, tokenizer, contexts, hypotheses, batch_size=4):
    """
    Compute total cross-entropy CE(hypothesis | context) for each pair.
    Returns list of CE values and list of hypothesis token lengths.
    """
    all_ce, all_lens = [], []

    for i in range(0, len(contexts), batch_size):
        ctx_batch = contexts[i:i + batch_size]
        hyp_batch = hypotheses[i:i + batch_size]

        # Encode context and hypothesis separately, then concatenate
        ctx_ids = [tokenizer.encode(c, add_special_tokens=True) for c in ctx_batch]
        hyp_ids = [tokenizer.encode(h, add_special_tokens=False) for h in hyp_batch]

        # Ensure all are plain lists
        ctx_ids = [list(ids) for ids in ctx_ids]
        hyp_ids = [list(ids) for ids in hyp_ids]

        combined = [c + h for c, h in zip(ctx_ids, hyp_ids)]
        max_len  = max(len(s) for s in combined)

        # Pad to max_len and build label mask (only score hypothesis tokens)
        input_ids = torch.full((len(combined), max_len), tokenizer.pad_token_id,
                               dtype=torch.long)
        labels    = torch.full((len(combined), max_len), -100, dtype=torch.long)

        for j, (comb, ctx, hyp) in enumerate(zip(combined, ctx_ids, hyp_ids)):
            L = len(comb)
            input_ids[j, :L] = torch.tensor(comb, dtype=torch.long)
            # Only compute loss on hypothesis tokens (ignore context)
            hyp_start = len(ctx)
            labels[j, hyp_start:L] = torch.tensor(hyp, dtype=torch.long)

        device = next(model.parameters()).device
        input_ids = input_ids.to(device)
        labels    = labels.to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=labels)

        # Extract per-example CE (not the mean reported by the model)
        # Recompute manually so we get per-example totals
        logits = outputs.logits  # (B, T, V)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        for j in range(len(combined)):
            mask = shift_labels[j] != -100
            if mask.sum() == 0:
                all_ce.append(0.0)
                all_lens.append(0)
                continue
            ce = F.cross_entropy(
                shift_logits[j][mask], shift_labels[j][mask], reduction='sum'
            ).item()
            all_ce.append(ce)
            all_lens.append(mask.sum().item())

    return all_ce, all_lens


# ---------------------------------------------------------------------------
# Load XCOPA for a given language
# ---------------------------------------------------------------------------

def load_xcopa(lang, n=None):
    """
    Load XCOPA dataset for a given language from HuggingFace.
    Returns list of examples in standard format:
      {'options': [{'context', 'hypothesis', 'domain_prefix'}, ...], 'label': int}
    """
    from datasets import load_dataset
    ds = load_dataset('cambridgeltl/xcopa', lang, split='test')
    if n:
        ds = ds.select(range(min(n, len(ds))))

    bridges = BRIDGE_WORDS.get(lang, BRIDGE_WORDS['en'])
    examples = []

    for row in ds:
        # 'question' is either 'cause' or 'effect'
        bridge  = bridges[row['question']]
        premise = ' ' + row['premise'][:-1] + bridge  # strip trailing period

        opts = [
            {
                'context':       premise,
                'hypothesis':    ' ' + row['choice1'][:1].lower() + row['choice1'][1:],
                'domain_prefix': bridge,
            },
            {
                'context':       premise,
                'hypothesis':    ' ' + row['choice2'][:1].lower() + row['choice2'][1:],
                'domain_prefix': bridge,
            },
        ]
        examples.append({'options': opts, 'label': row['label']})

    return examples


# ---------------------------------------------------------------------------
# Score one language
# ---------------------------------------------------------------------------

def score_language(model, tokenizer, examples, batch_size):
    """
    Score all examples with lm / tok_mean / pmi / dcpmi.
    Returns dict of method -> accuracy.
    """
    correct = {'lm': 0, 'tok_mean': 0, 'pmi': 0, 'dcpmi': 0}
    n = len(examples)

    for ex in tqdm(examples, desc='scoring', leave=False):
        opts     = ex['options']
        contexts = [o['context']       for o in opts]
        hyps     = [o['hypothesis']    for o in opts]
        domains  = [o['domain_prefix'] for o in opts]
        unconds  = [UNCOND_PREFIX]     * len(opts)
        label    = ex['label']

        cond_ce,   tok_lens = compute_ce_batch(model, tokenizer, contexts, hyps, batch_size)
        domain_ce, _        = compute_ce_batch(model, tokenizer, domains,  hyps, batch_size)
        uncond_ce, _        = compute_ce_batch(model, tokenizer, unconds,  hyps, batch_size)

        tok_mean = [ce / max(l, 1) for ce, l in zip(cond_ce, tok_lens)]
        pmi      = [u - c for u, c in zip(uncond_ce, cond_ce)]
        dcpmi    = [d - c for d, c in zip(domain_ce, cond_ce)]

        if int(np.argmin(cond_ce))  == label: correct['lm']       += 1
        if int(np.argmin(tok_mean)) == label: correct['tok_mean'] += 1
        if int(np.argmax(pmi))      == label: correct['pmi']       += 1
        if int(np.argmax(dcpmi))    == label: correct['dcpmi']     += 1

    return {k: correct[k] / n for k in correct}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Multilingual surface form competition with XCOPA'
    )
    parser.add_argument('--model',       default='mgpt',
                        choices=list(MODEL_ALIASES.keys()),
                        help='Multilingual model to use')
    parser.add_argument('--languages',   nargs='+',
                        default=['et', 'it', 'tr', 'id', 'zh', 'sw'],
                        help='XCOPA language codes to evaluate')
    parser.add_argument('--n',           type=int, default=500,
                        help='Examples per language (max 500)')
    parser.add_argument('--batch',       type=int, default=4)
    parser.add_argument('--seed',        type=int, default=42)
    parser.add_argument('--out',         type=str, default=None)
    parser.add_argument('--load-in-4bit', action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, tokenizer = load_model(args.model, args.load_in_4bit)

    all_results = {}

    for lang in args.languages:
        print(f'\n{"="*55}')
        print(f'Language: {lang}  ({MORPHOLOGY_TYPE.get(lang, "unknown")} morphology)')
        print(f'{"="*55}')

        try:
            examples = load_xcopa(lang, n=args.n)
        except Exception as e:
            print(f'  Could not load {lang}: {e}')
            continue

        accs = score_language(model, tokenizer, examples, args.batch)
        all_results[lang] = {
            'accuracies':  accs,
            'morphology':  MORPHOLOGY_TYPE.get(lang, 'unknown'),
            'n':           len(examples),
            'dcpmi_gain':  accs['dcpmi'] - accs['lm'],
        }

        print(f'  lm={accs["lm"]:.4f}  tok_mean={accs["tok_mean"]:.4f}  '
              f'pmi={accs["pmi"]:.4f}  dcpmi={accs["dcpmi"]:.4f}  '
              f'(DCPMI gain={accs["dcpmi"]-accs["lm"]:+.4f})')

    # Summary table
    print(f'\n{"="*65}')
    print(f'  Multilingual summary  (model={args.model})')
    print(f'{"="*65}')
    print(f'  {"lang":<6} {"morphology":<16} {"lm":>7} {"tok_mean":>9} '
          f'{"dcpmi":>7} {"gain":>7}')
    print(f'  {"-"*55}')

    # Sort by DCPMI gain descending to highlight where DCPMI helps most
    for lang in sorted(all_results, key=lambda l: -all_results[l]['dcpmi_gain']):
        r = all_results[lang]
        print(f'  {lang:<6} {r["morphology"]:<16} {r["accuracies"]["lm"]:>7.4f} '
              f'{r["accuracies"]["tok_mean"]:>9.4f} '
              f'{r["accuracies"]["dcpmi"]:>7.4f} {r["dcpmi_gain"]:>+7.4f}')
    print(f'{"="*65}')

    out_path = args.out or f'results_multilingual_{args.model}.json'
    with open(out_path, 'w') as f:
        json.dump({'model': args.model, 'results': all_results}, f, indent=2,
                  ensure_ascii=False)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
