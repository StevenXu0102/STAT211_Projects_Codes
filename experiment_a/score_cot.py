"""
score_cot.py — Chain-of-Thought + DCPMI experiment.

RESEARCH QUESTION:
    Does adding a self-generated reasoning chain as context improve DCPMI?
    Standard DCPMI scores options given only the premise.
    CoT DCPMI scores options given premise + model's own reasoning chain.

APPROACH:
    For each example:
    1. Prompt Llama 3 8B instruct to generate a reasoning chain.
    2. Score each answer option using 4 methods:
       - lm        : CE(option | premise)                  [baseline]
       - dcpmi     : CE(option | premise) - CE(option | domain_prefix)
       - cot_lm    : CE(option | premise + reasoning)      [CoT baseline]
       - cot_dcpmi : CE(option | premise + reasoning) - CE(option | domain_prefix)

KEY COMPARISON:
    dcpmi vs cot_dcpmi — does reasoning help DCPMI?
    lm    vs cot_lm    — does reasoning help raw LM?

DATASETS SUPPORTED:
    storycloze, copa, openbookqa

COT PROMPT FORMAT (per dataset):
    StoryCloze:
        "[4 sentences]. Think step by step about which ending is more plausible.
         Option A: [opt1]
         Option B: [opt2]
         Reasoning:"

    COPA:
        "[premise]. Think step by step about the most plausible [cause/effect].
         Option A: [opt1]
         Option B: [opt2]
         Reasoning:"

    OpenBookQA:
        "[question]. Think step by step.
         A) [opt1]  B) [opt2]  C) [opt3]  D) [opt4]
         Reasoning:"

Usage:
    python score_cot.py \\
        --model llama3-8b-instruct \\
        --dataset storycloze \\
        --data-path ../data/storycloze/dev.tsv \\
        --n 200 --batch 2 --load-in-4bit

    python score_cot.py \\
        --model llama3-8b-instruct \\
        --dataset copa \\
        --data-path ../data/copa/copa-dev.xml \\
        --n 200 --batch 2 --load-in-4bit
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, argparse, random
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_utils import load_model, compute_ce
from loaders     import LOADERS

UNCOND_PREFIX = ':'

# ---------------------------------------------------------------------------
# CoT prompt builders — one per dataset
# ---------------------------------------------------------------------------

def build_cot_prompt_storycloze(example):
    """
    Build a CoT prompt for StoryCloze.
    Returns the prompt string to send to the instruct model.
    """
    opts    = example['options']
    context = opts[0]['context']   # 4-sentence premise (same for both options)
    opt_a   = opts[0]['hypothesis'].strip()
    opt_b   = opts[1]['hypothesis'].strip()

    prompt = (
        f"{context}\n\n"
        f"Think step by step about which ending is more plausible.\n"
        f"Option A: {opt_a}\n"
        f"Option B: {opt_b}\n"
        f"Reasoning:"
    )
    return prompt


def build_cot_prompt_copa(example):
    """
    Build a CoT prompt for COPA.
    The context already includes the bridge word (' so' or ' because').
    """
    opts    = example['options']
    context = opts[0]['context'].strip()
    opt_a   = opts[0]['hypothesis'].strip()
    opt_b   = opts[1]['hypothesis'].strip()

    # Determine if asking for cause or effect from bridge word
    bridge = opts[0]['domain_prefix'].strip()
    task   = 'effect' if bridge == 'so' else 'cause'

    prompt = (
        f"{context}\n\n"
        f"Think step by step about the most plausible {task}.\n"
        f"Option A: {opt_a}\n"
        f"Option B: {opt_b}\n"
        f"Reasoning:"
    )
    return prompt


def build_cot_prompt_openbookqa(example):
    """
    Build a CoT prompt for OpenBookQA (4-choice).
    """
    opts     = example['options']
    question = opts[0]['context'].strip()
    labels   = ['A', 'B', 'C', 'D']

    choices_str = '  '.join(
        f"{labels[i]}) {opts[i]['hypothesis'].strip()}"
        for i in range(len(opts))
    )

    prompt = (
        f"{question}\n"
        f"{choices_str}\n\n"
        f"Think step by step.\n"
        f"Reasoning:"
    )
    return prompt


COT_PROMPT_BUILDERS = {
    'storycloze': build_cot_prompt_storycloze,
    'copa':       build_cot_prompt_copa,
    'openbookqa': build_cot_prompt_openbookqa,
}

# ---------------------------------------------------------------------------
# Generate reasoning chain
# ---------------------------------------------------------------------------

def generate_reasoning(model, tokenizer, prompt, max_new_tokens=150, device='cuda'):
    """
    Use the instruct model to generate a reasoning chain given the CoT prompt.
    Returns the generated reasoning string.
    """
    # Format as chat message for instruct model
    messages = [{'role': 'user', 'content': prompt}]

    if tokenizer.chat_template is not None:
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        input_text = prompt

    inputs = tokenizer(input_text, return_tensors='pt',
                       truncation=True, max_length=900).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy — deterministic reasoning
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs['input_ids'].shape[1]
    reasoning  = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    return reasoning.strip()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_example(model, tokenizer, example, reasoning, batch_size):
    """
    Score all options with 4 methods:
      lm        : CE(option | premise)
      dcpmi     : CE(option | premise) - CE(option | domain_prefix)
      cot_lm    : CE(option | premise + reasoning)
      cot_dcpmi : CE(option | premise + reasoning) - CE(option | domain_prefix)

    Returns (preds dict, scores dict)
    """
    opts     = example['options']
    hyps     = [o['hypothesis']    for o in opts]
    domains  = [o['domain_prefix'] for o in opts]

    # Standard contexts (premise only)
    contexts = [o['context'] for o in opts]

    # CoT contexts (premise + reasoning)
    cot_contexts = [o['context'] + ' ' + reasoning for o in opts]

    # Forward passes
    cond_ce,     tok_lens = compute_ce(model, tokenizer, contexts,     hyps,
                                        batch_size=batch_size, use_chat_template=False)
    cot_cond_ce, _        = compute_ce(model, tokenizer, cot_contexts, hyps,
                                        batch_size=batch_size, use_chat_template=False)
    domain_ce,   _        = compute_ce(model, tokenizer, domains,      hyps,
                                        batch_size=batch_size, use_chat_template=False)

    # Compute scores
    dcpmi     = [d - c for d, c in zip(domain_ce, cond_ce)]
    cot_dcpmi = [d - c for d, c in zip(domain_ce, cot_cond_ce)]

    preds = {
        'lm':        int(np.argmin(cond_ce)),
        'dcpmi':     int(np.argmax(dcpmi)),
        'cot_lm':    int(np.argmin(cot_cond_ce)),
        'cot_dcpmi': int(np.argmax(cot_dcpmi)),
    }
    raw_scores = {
        'lm':        cond_ce,
        'dcpmi':     dcpmi,
        'cot_lm':    cot_cond_ce,
        'cot_dcpmi': cot_dcpmi,
    }
    return preds, raw_scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

METHOD_KEYS = ['lm', 'dcpmi', 'cot_lm', 'cot_dcpmi']


def main():
    parser = argparse.ArgumentParser(
        description='Chain-of-Thought + DCPMI experiment'
    )
    parser.add_argument('--model',      required=True,
                        help='Instruct model, e.g. llama3-8b-instruct')
    parser.add_argument('--dataset',    required=True,
                        choices=['storycloze', 'copa', 'openbookqa'])
    parser.add_argument('--data-path',  required=True)
    parser.add_argument('--n',          type=int, default=None)
    parser.add_argument('--max-reasoning-tokens', type=int, default=150,
                        help='Max tokens for reasoning chain generation')
    parser.add_argument('--batch',      type=int, default=2)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--out',        type=str, default=None)
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--load-in-8bit', action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ── load model ────────────────────────────────────────────────────────────
    model, tokenizer, is_instruct = load_model(
        args.model,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    device = next(model.parameters()).device

    if not is_instruct:
        print(f'Warning: {args.model} is a base model. '
              f'CoT generation works best with instruct models.')

    # ── load data ─────────────────────────────────────────────────────────────
    examples = LOADERS[args.dataset](args.data_path)
    if args.n:
        examples = examples[:args.n]

    chance       = 1.0 / len(examples[0]['options'])
    prompt_builder = COT_PROMPT_BUILDERS[args.dataset]

    print(f'\n{"="*65}')
    print(f'Model   : {args.model}')
    print(f'Dataset : {args.dataset}  ({len(examples)} examples)')
    print(f'Chance  : {chance:.3f}')
    print(f'{"="*65}\n')

    correct     = {k: 0 for k in METHOD_KEYS}
    all_results = []

    for ex in tqdm(examples, desc='scoring'):
        label = ex['label']

        # Step 1: Generate reasoning chain
        cot_prompt = prompt_builder(ex)
        reasoning  = generate_reasoning(
            model, tokenizer, cot_prompt,
            max_new_tokens=args.max_reasoning_tokens,
            device=device,
        )

        # Step 2: Score all options with all 4 methods
        preds, scores = score_example(model, tokenizer, ex, reasoning, args.batch)

        for k in METHOD_KEYS:
            if preds[k] == label:
                correct[k] += 1

        all_results.append({
            'label':     label,
            'reasoning': reasoning,
            'preds':     preds,
            'scores':    scores,
        })

    n    = len(all_results)
    accs = {k: correct[k] / n for k in METHOD_KEYS}

    # ── print results ─────────────────────────────────────────────────────────
    print(f'\n{"="*65}')
    print(f'Results  |  model={args.model}  dataset={args.dataset}  n={n}')
    print(f'{"="*65}')
    print(f'  {"method":<14} {"accuracy":>10}  {"vs chance":>10}')
    print(f'  {"-"*38}')
    for k in METHOD_KEYS:
        print(f'  {k:<14} {accs[k]:>10.4f}  {accs[k]-chance:>+10.4f}')

    # Key comparison
    print(f'\n  Key comparison:')
    gain = accs["cot_dcpmi"] - accs["dcpmi"]
    print(f'  cot_dcpmi vs dcpmi : {gain:+.4f}  '
          f'({"CoT helps DCPMI" if gain > 0 else "CoT hurts DCPMI"})')
    gain2 = accs["cot_lm"] - accs["lm"]
    print(f'  cot_lm    vs lm    : {gain2:+.4f}  '
          f'({"CoT helps LM" if gain2 > 0 else "CoT hurts LM"})')
    print('='*65)

    # ── save ──────────────────────────────────────────────────────────────────
    out_path = args.out or (
        f'results_cot_{args.dataset}_{args.model}_n{n}.json'
    )
    with open(out_path, 'w') as f:
        json.dump({
            'model':      args.model,
            'dataset':    args.dataset,
            'n':          n,
            'chance':     chance,
            'accuracies': accs,
            'results':    all_results,
        }, f, indent=2)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    main()
