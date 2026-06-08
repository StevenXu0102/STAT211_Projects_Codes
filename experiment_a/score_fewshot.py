"""
score_fewshot.py — Few-shot prompting vs DCPMI experiment.

Compares 4 conditions on multiple-choice datasets:
  (a) zero-shot LM    — baseline, no demonstrations
  (b) zero-shot DCPMI — paper's method, no demonstrations
  (c) K-shot LM       — K in-context examples, plain LM scoring
  (d) K-shot DCPMI    — K in-context examples + DCPMI scoring

KEY QUESTION:
  Does K-shot LM ≈ zero-shot DCPMI?
  If yes: DCPMI approximates what demonstrations do naturally.
  If K-shot DCPMI > K-shot LM: demonstrations + DCPMI are complementary.
  If K-shot LM > zero-shot DCPMI: demonstrations are more powerful than DCPMI.

HOW FEW-SHOT WORKS:
  For each test example, sample K demonstration examples from the same dataset
  (excluding the test example itself). Format them as:
    [context_1][correct_answer_1]
    [context_2][correct_answer_2]
    ...
    [context_K][correct_answer_K]
    [test_context][option_to_score]

  The demonstrations are prepended to the context before scoring.
  Domain prefix stays the same — only the context changes.

DATASETS SUPPORTED:
  storycloze, copa, openbookqa

Usage:
  python score_fewshot.py \\
      --model gpt2-xl --dataset storycloze \\
      --data-path ../data/storycloze/dev.tsv \\
      --n 500 --k 1 3 5

  python score_fewshot.py \\
      --model llama3-8b --dataset copa \\
      --data-path ../data/copa/copa-dev.xml \\
      --n 500 --k 3 --load-in-4bit
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, argparse, random, copy
import numpy as np
import torch
from tqdm import tqdm

from model_utils import load_model, compute_ce
from loaders     import LOADERS

UNCOND_PREFIX = ':'


# ---------------------------------------------------------------------------
# Demonstration formatters
# Each returns a string that represents one demonstration example.
# The string is prepended to the test context.
# ---------------------------------------------------------------------------

def format_demo_storycloze(example):
    """
    Context (4 sentences) + correct ending, separated by newline.
    Example:
      Mary was hungry. She went to the kitchen. She opened the fridge. She was tired.
       She made a sandwich.
    """
    ctx    = example['options'][0]['context']
    label  = example['label']
    ending = example['options'][label]['hypothesis']
    return f'{ctx}{ending}\n\n'


def format_demo_copa(example):
    """
    Premise + bridge + correct continuation.
    Example:
      The man turned off the faucet because he was done washing.
    """
    opt   = example['options'][example['label']]
    return f'{opt["context"]}{opt["hypothesis"]}\n\n'


def format_demo_openbookqa(example):
    """
    Question stem + correct answer.
    Example:
      Frilled sharks live far beneath the ocean the answer is: Deep sea animals
    """
    opt  = example['options'][example['label']]
    dp   = opt['domain_prefix']
    return f'{opt["context"]}{dp}{opt["hypothesis"]}\n\n'


DEMO_FORMATTERS = {
    'storycloze': format_demo_storycloze,
    'copa':       format_demo_copa,
    'openbookqa': format_demo_openbookqa,
}


# ---------------------------------------------------------------------------
# Build few-shot context
# ---------------------------------------------------------------------------

def build_fewshot_context(test_example, all_examples, k, dataset, rng, test_idx):
    """
    Sample k demonstration examples (excluding the test example),
    format them, and prepend to the test context.

    Returns a modified copy of test_example with the few-shot prefix
    prepended to each option's context.
    """
    # sample k demos from pool (exclude current test example)
    pool = [ex for i, ex in enumerate(all_examples) if i != test_idx]
    demos = rng.sample(pool, min(k, len(pool)))

    formatter = DEMO_FORMATTERS[dataset]
    prefix = ''.join(formatter(d) for d in demos)

    # prepend prefix to context of each option
    new_example = copy.deepcopy(test_example)
    for opt in new_example['options']:
        opt['context'] = prefix + opt['context']
    return new_example


# ---------------------------------------------------------------------------
# Scoring (same logic as score.py)
# ---------------------------------------------------------------------------

def score_example(model, tokenizer, example, batch_size, methods):
    opts     = example['options']
    contexts = [o['context']       for o in opts]
    hyps     = [o['hypothesis']    for o in opts]

    need_cond   = bool(methods)
    need_domain = 'dcpmi' in methods
    need_uncond = 'pmi'   in methods

    cond_ce, tok_lens = compute_ce(
        model, tokenizer, contexts, hyps,
        batch_size=batch_size, use_chat_template=False,
    ) if need_cond else (None, None)

    if need_domain:
        domains   = [o['domain_prefix'] for o in opts]
        domain_ce, _ = compute_ce(
            model, tokenizer, domains, hyps,
            batch_size=batch_size, use_chat_template=False,
        )
    else:
        domain_ce = None

    if need_uncond:
        unconds   = [UNCOND_PREFIX for _ in opts]
        uncond_ce, _ = compute_ce(
            model, tokenizer, unconds, hyps,
            batch_size=batch_size, use_chat_template=False,
        )
    else:
        uncond_ce = None

    preds, raw_scores = {}, {}

    if 'lm' in methods:
        preds['lm']       = int(np.argmin(cond_ce))
        raw_scores['lm']  = cond_ce

    if 'tok_mean' in methods:
        tok_mean = [ce / max(l, 1) for ce, l in zip(cond_ce, tok_lens)]
        preds['tok_mean']      = int(np.argmin(tok_mean))
        raw_scores['tok_mean'] = tok_mean

    if 'pmi' in methods:
        pmi = [u - c for u, c in zip(uncond_ce, cond_ce)]
        preds['pmi']      = int(np.argmax(pmi))
        raw_scores['pmi'] = pmi

    if 'dcpmi' in methods:
        dcpmi = [d - c for d, c in zip(domain_ce, cond_ce)]
        preds['dcpmi']      = int(np.argmax(dcpmi))
        raw_scores['dcpmi'] = dcpmi

    return preds, raw_scores


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Few-shot prompting vs DCPMI experiment'
    )
    parser.add_argument('--model',      required=True)
    parser.add_argument('--dataset',    required=True,
                        choices=['storycloze', 'copa', 'openbookqa'])
    parser.add_argument('--data-path',  required=True)
    parser.add_argument('--n',          type=int, default=None,
                        help='Limit to first N test examples')
    parser.add_argument('--k',          type=int, nargs='+', default=[1, 3, 5],
                        help='Number of demonstrations to use (can pass multiple)')
    parser.add_argument('--batch',      type=int, default=4)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--out',        type=str, default=None)
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--load-in-8bit', action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)

    if args.dataset not in DEMO_FORMATTERS:
        raise ValueError(f'Few-shot not supported for {args.dataset}. '
                         f'Supported: {list(DEMO_FORMATTERS.keys())}')

    # ── load model ────────────────────────────────────────────────────────────
    model, tokenizer, is_instruct = load_model(
        args.model,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )

    # ── load data ─────────────────────────────────────────────────────────────
    all_examples = LOADERS[args.dataset](args.data_path)
    test_examples = all_examples[:args.n] if args.n else all_examples

    chance  = 1.0 / len(test_examples[0]['options'])
    methods = ['lm', 'tok_mean', 'pmi', 'dcpmi']

    print(f'\n{"="*65}')
    print(f'Model   : {args.model}')
    print(f'Dataset : {args.dataset}  ({len(test_examples)} test examples)')
    print(f'K values: {args.k}')
    print(f'Chance  : {chance:.3f}')
    print(f'{"="*65}\n')

    # ── conditions to run ─────────────────────────────────────────────────────
    # (label, k_value)  k=0 means zero-shot
    conditions = [('zero-shot', 0)] + [(f'{k}-shot', k) for k in args.k]

    all_results  = {label: [] for label, _ in conditions}
    correct      = {label: {m: 0 for m in methods} for label, _ in conditions}

    for idx, ex in enumerate(tqdm(test_examples, desc='scoring')):
        label = ex['label']

        for cond_label, k in conditions:
            if k == 0:
                scored_ex = ex
            else:
                scored_ex = build_fewshot_context(
                    ex, all_examples, k, args.dataset, rng, idx
                )

            preds, scores = score_example(
                model, tokenizer, scored_ex, args.batch, methods
            )

            for m in methods:
                if preds[m] == label:
                    correct[cond_label][m] += 1

            all_results[cond_label].append({
                'label': label,
                'preds': preds,
                'scores': scores,
            })

    n = len(test_examples)

    # ── print results ─────────────────────────────────────────────────────────
    print(f'\n{"="*70}')
    print(f'Results  |  model={args.model}  dataset={args.dataset}  n={n}')
    print(f'{"="*70}')
    col_w = 11
    header = f'  {"condition":<16}' + ''.join(f'{m:>{col_w}}' for m in methods)
    print(header)
    print(f'  {"-"*60}')

    accs = {}
    for cond_label, _ in conditions:
        accs[cond_label] = {m: correct[cond_label][m] / n for m in methods}
        row = f'  {cond_label:<16}'
        for m in methods:
            row += f'{accs[cond_label][m]:>{col_w}.4f}'
        print(row)

    print(f'{"="*70}')

    # ── highlight key comparison ───────────────────────────────────────────────
    print(f'\nKey comparison (chance={chance:.3f}):')
    zs_lm    = accs['zero-shot']['lm']
    zs_dcpmi = accs['zero-shot']['dcpmi']
    print(f'  zero-shot LM    = {zs_lm:.4f}  ({zs_lm-chance:+.4f} vs chance)')
    print(f'  zero-shot DCPMI = {zs_dcpmi:.4f}  ({zs_dcpmi-chance:+.4f} vs chance)')
    for k in args.k:
        lbl = f'{k}-shot'
        ks_lm    = accs[lbl]['lm']
        ks_dcpmi = accs[lbl]['dcpmi']
        gap = ks_lm - zs_dcpmi
        print(f'  {lbl} LM       = {ks_lm:.4f}  ({ks_lm-chance:+.4f} vs chance)'
              f'  [{gap:+.4f} vs zero-shot DCPMI]')
        print(f'  {lbl} DCPMI    = {ks_dcpmi:.4f}  ({ks_dcpmi-chance:+.4f} vs chance)')

    # ── save ──────────────────────────────────────────────────────────────────
    out_path = args.out or (
        f'results_fewshot_{args.dataset}_{args.model}'
        f'_k{"_".join(str(k) for k in args.k)}_n{n}.json'
    )
    with open(out_path, 'w') as f:
        json.dump({
            'model':      args.model,
            'dataset':    args.dataset,
            'n':          n,
            'k_values':   args.k,
            'chance':     chance,
            'accuracies': accs,
            'results':    all_results,
        }, f, indent=2)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
