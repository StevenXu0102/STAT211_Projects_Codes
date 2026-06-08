"""
score_openended.py — DCPMI reranking for open-ended text generation.

For each example:
  1. Generate N candidate continuations from the model (sampling).
  2. Score each candidate with lm / tok_mean / pmi / dcpmi.
  3. Pick the best candidate per method.
  4. Evaluate against the gold reference: ROUGE-L, BERTScore, SBERT cosine.

Supports all modern models via model_utils.py (gpt2-xl, llama3-8b, neo-2.7b, etc.)

Datasets supported:
  storycloze  — story completion (dev.tsv)
  squad       — reading comprehension (dev.csv)
  triviaqa    — trivia QA (dev.csv)
  xsum        — summarisation (test.csv)
  dailydialog — dialogue response (test.csv)
  ectsum      — earnings call summarisation (CSV with ect, eg_summary columns)

Usage:
  python score_openended.py \\
      --model gpt2-xl --dataset storycloze \\
      --data-path ../../data/storycloze/dev.tsv \\
      --n 200 --n-candidates 20

  python score_openended.py \\
      --model llama3-8b --dataset xsum \\
      --data-path ../../data/xsum/test.csv \\
      --n 100 --n-candidates 10 --load-in-4bit
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, argparse, random, csv
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from model_utils import load_model, compute_ce

try:
    from bert_score import score as bert_score_fn
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Dataset loaders — return list of (prompt, gold) pairs
# ---------------------------------------------------------------------------

def load_storycloze(path):
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            prompt = ' '.join([row['InputSentence1'], row['InputSentence2'],
                               row['InputSentence3'], row['InputSentence4']])
            correct_idx = int(row['AnswerRightEnding']) - 1
            gold = row[f'RandomFifthSentenceQuiz{correct_idx + 1}']
            examples.append((prompt, gold))
    return examples


def load_squad(path):
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f):
            prompt = f"{row['context']} Question: {row['question']} Answer:"
            examples.append((prompt, row['answer']))
    return examples


def load_triviaqa(path):
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f):
            prompt = f"Question: {row['question']} Answer:"
            examples.append((prompt, row['answer']))
    return examples


def load_xsum(path):
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f):
            prompt = f"{row['document']} TL;DR:"
            examples.append((prompt, row['summary']))
    return examples


def load_dailydialog(path):
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f):
            examples.append((row['context'], row['response']))
    return examples


def load_ectsum(path):
    """
    Load ECTSum earnings-call summarisation dataset.
    Expects a CSV with columns: ect, eg_summary
      ect        — earnings call transcript (input document)
      eg_summary — expert-generated bullet-point summary (gold reference)
    Download from: https://github.com/rajdeep345/ECTSum
    The prompt mirrors the XSum setup: append ' TL;DR:' to the document.
    """
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f):
            transcript = row['ect'].strip()
            summary    = row['eg_summary'].strip()
            prompt = f"{transcript} TL;DR:"
            examples.append((prompt, summary))
    return examples


LOADERS = {
    'storycloze':  load_storycloze,
    'squad':       load_squad,
    'triviaqa':    load_triviaqa,
    'xsum':        load_xsum,
    'dailydialog': load_dailydialog,
    'ectsum':      load_ectsum,
}

DOMAIN_PREFIXES = {
    'storycloze':  ' The story continues:',
    'squad':       ' Answer:',
    'triviaqa':    ' Answer:',
    'xsum':        ' TL;DR:',
    'dailydialog': ' Response:',
    'ectsum':      ' TL;DR:',
}

MAX_NEW_TOKENS = {
    'storycloze':  40,
    'squad':       10,
    'triviaqa':    10,
    'xsum':        50,
    'dailydialog': 30,
    'ectsum':      60,
}


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def generate_candidates(model, tokenizer, prompt, n_candidates, max_new_tokens,
                        temperature=1.0, top_p=0.9):
    """Sample n_candidates continuations from the model given prompt."""
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True,
                       max_length=900).to(next(model.parameters()).device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=n_candidates,
            pad_token_id=tokenizer.eos_token_id,
        )
    prompt_len = inputs['input_ids'].shape[1]
    candidates = [
        tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip()
        for out in outputs
    ]
    # remove empty candidates
    candidates = [c for c in candidates if c.strip()]
    return candidates


# ---------------------------------------------------------------------------
# Scoring candidates
# ---------------------------------------------------------------------------

UNCOND_PREFIX = ':'


def score_candidates(model, tokenizer, prompt, candidates, domain_prefix, batch):
    """
    Score each candidate with lm / tok_mean / pmi / dcpmi.
    Returns dict: method → list of scores (one per candidate).
    lm / tok_mean: lower is better.
    pmi / dcpmi: higher is better.
    """
    contexts = [prompt]         * len(candidates)
    domains  = [domain_prefix]  * len(candidates)
    unconds  = [UNCOND_PREFIX]  * len(candidates)

    cond_ce,   tok_lens = compute_ce(model, tokenizer, contexts, candidates,
                                      batch_size=batch, use_chat_template=False)
    domain_ce, _        = compute_ce(model, tokenizer, domains,  candidates,
                                      batch_size=batch, use_chat_template=False)
    uncond_ce, _        = compute_ce(model, tokenizer, unconds,  candidates,
                                      batch_size=batch, use_chat_template=False)

    tok_mean = [ce / max(l, 1) for ce, l in zip(cond_ce, tok_lens)]
    pmi      = [u - c for u, c in zip(uncond_ce, cond_ce)]
    dcpmi    = [d - c for d, c in zip(domain_ce, cond_ce)]

    return {
        'lm':       cond_ce,
        'tok_mean': tok_mean,
        'pmi':      pmi,
        'dcpmi':    dcpmi,
    }


def pick_best(candidates, scores):
    """Return the best candidate per method."""
    return {
        'lm':       candidates[int(np.argmin(scores['lm']))],
        'tok_mean': candidates[int(np.argmin(scores['tok_mean']))],
        'pmi':      candidates[int(np.argmax(scores['pmi']))],
        'dcpmi':    candidates[int(np.argmax(scores['dcpmi']))],
    }


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def rouge_l(hyp, ref):
    """Token-level ROUGE-L F1."""
    hyp_toks = hyp.lower().split()
    ref_toks = ref.lower().split()
    if not hyp_toks or not ref_toks:
        return 0.0
    m, n = len(ref_toks), len(hyp_toks)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_toks[i - 1] == hyp_toks[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs  = dp[m][n]
    prec = lcs / n
    rec  = lcs / m
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

METHOD_KEYS = ['lm', 'tok_mean', 'pmi', 'dcpmi']


def evaluate(model, tokenizer, examples, domain_prefix,
             n_candidates, max_new_tokens, temperature, top_p,
             batch, sbert_model, device):

    all_results = []

    max_ctx = getattr(tokenizer, 'model_max_length', 1024)
    if max_ctx > 100000:
        max_ctx = 2048

    for prompt, gold in tqdm(examples, desc='scoring'):
        # Skip examples where prompt alone exceeds model context limit
        prompt_len = len(tokenizer.encode(prompt))
        if prompt_len > max_ctx - max_new_tokens:
            continue

        candidates = generate_candidates(
            model, tokenizer, prompt, n_candidates, max_new_tokens,
            temperature=temperature, top_p=top_p,
        )
        if not candidates:
            continue
        scores = score_candidates(model, tokenizer, prompt, candidates,
                                   domain_prefix, batch)
        best = pick_best(candidates, scores)

        all_results.append({
            'prompt':     prompt,
            'gold':       gold,
            'best':       best,
            'candidates': candidates,
        })

    n = len(all_results)

    # ROUGE-L
    for r in all_results:
        r['rouge_l'] = {k: rouge_l(r['best'][k], r['gold']) for k in METHOD_KEYS}
    mean_rouge = {k: sum(r['rouge_l'][k] for r in all_results) / n for k in METHOD_KEYS}

    # BERTScore
    mean_bertscore = {}
    if BERTSCORE_AVAILABLE:
        print('Computing BERTScore...')
        all_hyps = [r['best'][k] for r in all_results for k in METHOD_KEYS]
        all_refs = [r['gold']    for r in all_results for k in METHOD_KEYS]
        _, _, F1 = bert_score_fn(all_hyps, all_refs, lang='en',
                                  device=device, verbose=False)
        F1 = F1.tolist()
        for i, r in enumerate(all_results):
            r['bertscore'] = {k: F1[i * len(METHOD_KEYS) + j]
                              for j, k in enumerate(METHOD_KEYS)}
        mean_bertscore = {k: sum(r['bertscore'][k] for r in all_results) / n
                          for k in METHOD_KEYS}

    # SBERT
    mean_sbert = {}
    if sbert_model is not None:
        print('Computing SBERT similarity...')
        all_hyps = [r['best'][k] for r in all_results for k in METHOD_KEYS]
        all_refs = [r['gold']    for r in all_results for k in METHOD_KEYS]
        emb_h = sbert_model.encode(all_hyps, convert_to_tensor=True)
        emb_r = sbert_model.encode(all_refs,  convert_to_tensor=True)
        sims  = F.cosine_similarity(emb_h, emb_r, dim=1).tolist()
        for i, r in enumerate(all_results):
            r['sbert'] = {k: sims[i * len(METHOD_KEYS) + j]
                          for j, k in enumerate(METHOD_KEYS)}
        mean_sbert = {k: sum(r['sbert'][k] for r in all_results) / n
                      for k in METHOD_KEYS}

    return all_results, mean_rouge, mean_bertscore, mean_sbert


def print_results(dataset, model_name, n, mean_rouge, mean_bertscore, mean_sbert):
    print(f'\n{"="*65}')
    print(f'Results  |  model={model_name}  dataset={dataset}  n={n}')
    print(f'{"="*65}')
    header = f'  {"method":<12} {"rouge_l":>8}'
    if mean_bertscore: header += f'  {"bertscore":>9}'
    if mean_sbert:     header += f'  {"sbert":>7}'
    print(header)
    print(f'  {"-"*50}')
    for k in METHOD_KEYS:
        row = f'  {k:<12} {mean_rouge[k]:>8.4f}'
        if mean_bertscore: row += f'  {mean_bertscore[k]:>9.4f}'
        if mean_sbert:     row += f'  {mean_sbert[k]:>7.4f}'
        print(row)
    print('='*65)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='DCPMI reranking for open-ended generation datasets'
    )
    parser.add_argument('--model',         required=True)
    parser.add_argument('--dataset',       required=True, choices=list(LOADERS.keys()))
    parser.add_argument('--data-path',     required=True)
    parser.add_argument('--n',             type=int, default=None,
                        help='Limit to first N examples')
    parser.add_argument('--n-candidates',  type=int, default=20,
                        help='Number of candidates to generate per example')
    parser.add_argument('--max-new-tokens',type=int, default=None,
                        help='Max tokens to generate (default: dataset-specific)')
    parser.add_argument('--temperature',   type=float, default=1.0)
    parser.add_argument('--top-p',         type=float, default=0.9)
    parser.add_argument('--domain-prefix', type=str,   default=None,
                        help='Override DCPMI domain prefix')
    parser.add_argument('--batch',         type=int,   default=4)
    parser.add_argument('--seed',          type=int,   default=42)
    parser.add_argument('--out',           type=str,   default=None)
    parser.add_argument('--load-in-4bit',  action='store_true')
    parser.add_argument('--load-in-8bit',  action='store_true')
    parser.add_argument('--no-bertscore',  action='store_true')
    parser.add_argument('--no-sbert',      action='store_true')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ── load LM ──────────────────────────────────────────────────────────────
    model, tokenizer, _ = load_model(
        args.model,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    device = next(model.parameters()).device

    # ── load SBERT (optional) ─────────────────────────────────────────────────
    sbert_model = None
    if SBERT_AVAILABLE and not args.no_sbert:
        print('Loading Sentence-BERT...')
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    if not BERTSCORE_AVAILABLE or args.no_bertscore:
        print('BERTScore disabled.')

    # ── load data ─────────────────────────────────────────────────────────────
    examples = LOADERS[args.dataset](args.data_path)
    if args.n:
        examples = examples[:args.n]

    domain_prefix  = args.domain_prefix  or DOMAIN_PREFIXES[args.dataset]
    max_new_tokens = args.max_new_tokens or MAX_NEW_TOKENS[args.dataset]

    print(f'\n{"="*65}')
    print(f'Model        : {args.model}')
    print(f'Dataset      : {args.dataset}  ({len(examples)} examples)')
    print(f'Candidates   : {args.n_candidates}')
    print(f'Max tokens   : {max_new_tokens}')
    print(f'Domain prefix: {domain_prefix!r}')
    print(f'{"="*65}\n')

    # ── evaluate ──────────────────────────────────────────────────────────────
    all_results, mean_rouge, mean_bertscore, mean_sbert = evaluate(
        model, tokenizer, examples,
        domain_prefix, args.n_candidates, max_new_tokens,
        args.temperature, args.top_p, args.batch,
        sbert_model, device,
    )

    n = len(all_results)
    print_results(args.dataset, args.model, n,
                  mean_rouge, mean_bertscore, mean_sbert)

    # ── save ─────────────────────────────────────────────────────────────────
    out_path = args.out or f'results_{args.dataset}_{args.model}_n{n}.json'
    with open(out_path, 'w') as f:
        json.dump({
            'model':         args.model,
            'dataset':       args.dataset,
            'n':             n,
            'n_candidates':  args.n_candidates,
            'domain_prefix': domain_prefix,
            'mean_rouge_l':  mean_rouge,
            'mean_bertscore':mean_bertscore,
            'mean_sbert':    mean_sbert,
            'results':       all_results,
        }, f, indent=2)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    main()
