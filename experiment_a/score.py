"""
score.py — zero-shot multiple-choice scoring with LM / tok_mean / PMI / DCPMI.

Methods:
  lm        argmin CE(option | context)
  tok_mean  argmin CE / n_tokens
  pmi       argmax CE(option | ':') - CE(option | context)
  dcpmi     argmax CE(option | domain_prefix) - CE(option | context)  ← paper's main method

Usage:
  python score.py --model gpt2-xl --dataset storycloze \\
      --data-path ../data/storycloze/dev.tsv --n 500

  python score.py --model llama3-8b --dataset copa \\
      --data-path ../data/copa/copa-dev.xml --load-in-4bit

  # Only compute DCPMI (faster — skips unnecessary forward passes):
  python score.py --model gpt2-xl --dataset storycloze \\
      --data-path ../data/storycloze/dev.tsv --methods dcpmi \\
      --domain-prefix " And then"
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, argparse, random
import numpy as np
import torch
from tqdm import tqdm

from model_utils import load_model, compute_ce
from loaders     import LOADERS

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

UNCOND_PREFIX = ':'


def score_example(model, tokenizer, example, batch_size,
                   use_chat_template=False, methods=None):
    """
    Score all options in one example.
    methods: subset of ['lm','tok_mean','pmi','dcpmi'].
             Skips unnecessary CE forward passes.
             Default (None) computes all four.
    """
    if methods is None:
        methods = ['lm', 'tok_mean', 'pmi', 'dcpmi']

    opts     = example['options']
    contexts = [o['context']    for o in opts]
    hyps     = [o['hypothesis'] for o in opts]

    need_cond   = bool(methods)
    need_domain = 'dcpmi' in methods
    need_uncond = 'pmi'   in methods

    cond_ce, tok_lens = compute_ce(
        model, tokenizer, contexts, hyps,
        batch_size=batch_size, use_chat_template=use_chat_template,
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
        description='Score multiple-choice datasets with LM / tok_mean / PMI / DCPMI'
    )
    parser.add_argument('--model',      required=True)
    parser.add_argument('--dataset',    required=True, choices=list(LOADERS.keys()))
    parser.add_argument('--data-path',  required=True)
    parser.add_argument('--domain-prefix', default=None,
                        help='Override the DCPMI domain prefix')
    parser.add_argument('--use-chat-template', action='store_true')
    parser.add_argument('--methods', nargs='+',
                        choices=['lm', 'tok_mean', 'pmi', 'dcpmi'],
                        default=['lm', 'tok_mean', 'pmi', 'dcpmi'])
    parser.add_argument('--batch',      type=int, default=4)
    parser.add_argument('--n',          type=int, default=None)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--out',        type=str, default=None)
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--load-in-8bit', action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    model, tokenizer, is_instruct = load_model(
        args.model,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    use_chat = args.use_chat_template
    if use_chat and not is_instruct:
        print(f'Warning: --use-chat-template on a base model — results may be odd.')
    if use_chat and tokenizer.chat_template is None:
        print(f'Warning: no chat_template found. Falling back to plain LM scoring.')
        use_chat = False

    examples = LOADERS[args.dataset](args.data_path)
    if args.n:
        examples = examples[:args.n]

    if args.domain_prefix is not None:
        for ex in examples:
            for opt in ex['options']:
                opt['domain_prefix'] = args.domain_prefix

    print(f'\n{"="*60}')
    print(f'Model   : {args.model}  (instruct={is_instruct}, chat={use_chat})')
    print(f'Dataset : {args.dataset}  ({len(examples)} examples)')
    print(f'Methods : {args.methods}')
    print(f'Domain prefix sample: {examples[0]["options"][0]["domain_prefix"]!r}')
    print(f'{"="*60}\n')

    METHOD_KEYS = args.methods
    correct     = {k: 0 for k in METHOD_KEYS}
    all_results = []

    for ex in tqdm(examples, desc='scoring'):
        preds, scores = score_example(model, tokenizer, ex, args.batch,
                                      use_chat, methods=METHOD_KEYS)
        label = ex['label']
        for k in METHOD_KEYS:
            if preds[k] == label:
                correct[k] += 1
        all_results.append({
            'label':     label,
            'n_options': len(ex['options']),
            'preds':     preds,
            'scores':    scores,
        })

    n    = len(all_results)
    accs = {k: correct[k] / n for k in METHOD_KEYS}

    print(f'\n{"="*60}')
    print(f'Results  |  model={args.model}  dataset={args.dataset}  n={n}')
    print(f'         |  instruct={is_instruct}  chat_template={use_chat}')
    print(f'{"="*60}')
    chance = 1.0 / len(examples[0]['options'])
    print(f'  {"method":<12} {"accuracy":>10}    (chance={chance:.3f})')
    print(f'  {"-"*35}')
    for k in METHOD_KEYS:
        print(f'  {k:<12} {accs[k]:>10.4f}    ({accs[k]-chance:+.4f} vs chance)')
    print('='*60)

    chat_tag = '_chat' if use_chat else ''
    out_path = args.out or f'results_{args.dataset}_{args.model}{chat_tag}_n{n}.json'
    with open(out_path, 'w') as f:
        json.dump({
            'model':             args.model,
            'dataset':           args.dataset,
            'n':                 n,
            'is_instruct':       is_instruct,
            'use_chat_template': use_chat,
            'domain_prefix':     examples[0]['options'][0]['domain_prefix'],
            'accuracies':        accs,
            'chance':            chance,
            'results':           all_results,
        }, f, indent=2)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    main()
