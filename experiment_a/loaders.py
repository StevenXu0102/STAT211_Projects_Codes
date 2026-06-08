"""
loaders.py — data loaders for all supported datasets.

Each loader returns a list of examples:
  {
    'options': [
       { 'context':       str,   # premise / question context
         'hypothesis':    str,   # answer option to score
         'domain_prefix': str,   # per-dataset prefix for DCPMI
       }, ...
    ],
    'label': int   # index of the correct option
  }
"""

import json, csv
import xml.etree.ElementTree as ET


def _make_option(context, hypothesis, domain_prefix):
    return {
        'context':       context,
        'hypothesis':    hypothesis,
        'domain_prefix': domain_prefix,
    }


def load_storycloze(path):
    dp = ' The story continues:'
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            ctx = ' '.join([row['InputSentence1'], row['InputSentence2'],
                            row['InputSentence3'], row['InputSentence4']])
            correct = int(row['AnswerRightEnding']) - 1
            opts = [
                _make_option(ctx, row['RandomFifthSentenceQuiz1'], dp),
                _make_option(ctx, row['RandomFifthSentenceQuiz2'], dp),
            ]
            examples.append({'options': opts, 'label': correct})
    return examples


def load_hellaswag(path):
    dp = ' The next sentence:'
    examples = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row['label'] == '':
                continue
            ctx  = row['ctx']
            opts = [_make_option(ctx, e, dp) for e in row['endings']]
            examples.append({'options': opts, 'label': int(row['label'])})
    return examples


def load_boolq(path):
    dp = ' Answer:'
    examples = []
    with open(path) as f:
        for line in f:
            row    = json.loads(line)
            prompt = f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:"
            opts   = [
                _make_option(prompt, ' Yes', dp),
                _make_option(prompt, ' No',  dp),
            ]
            label  = 0 if row['label'] else 1
            examples.append({'options': opts, 'label': label})
    return examples


def load_rocstories(path):
    dp = ' The story continues:'
    examples = []
    with open(path) as f:
        for row in csv.DictReader(f):
            ctx  = ' '.join([row['sentence1'], row['sentence2'],
                             row['sentence3'], row['sentence4']])
            opts = [_make_option(ctx, row['sentence5'], dp)]
            examples.append({'options': opts, 'label': 0})
    return examples


def load_copa(path):
    examples = []
    root = ET.parse(path).getroot()
    for item in root.findall('item'):
        value    = item.get('most-plausible-alternative')
        asks_for = item.get('asks-for')
        children = list(item)
        p  = children[0].text
        a1 = children[1].text[:1].lower() + children[1].text[1:]
        a2 = children[2].text[:1].lower() + children[2].text[1:]
        bridge  = ' so' if asks_for == 'effect' else ' because'
        premise = ' ' + p[:-1] + bridge
        opts = [
            _make_option(premise, ' ' + a1, bridge),
            _make_option(premise, ' ' + a2, bridge),
        ]
        examples.append({'options': opts, 'label': int(value) - 1})
    return examples


def load_obqa(path):
    abc2idx = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
    dp = ' the answer is:'
    examples = []
    with open(path) as f:
        for line in f:
            j     = json.loads(line)
            stem  = j['question']['stem']
            label = abc2idx[j['answerKey']]
            opts  = [_make_option(stem, ' ' + c['text'], dp)
                     for c in j['question']['choices']]
            examples.append({'options': opts, 'label': label})
    return examples


def load_paraphrased(path):
    """Load JSON produced by paraphrase_options.py."""
    with open(path) as f:
        return json.load(f)


def load_mmlu_economics(path):
    """
    Load an MMLU economics CSV (test or dev split).
    Expects columns: question, A, B, C, D, answer
    Covers econometrics / microeconomics / macroeconomics subsets.
    Download from: https://huggingface.co/datasets/cais/mmlu
      e.g. data/econometrics/test-00000-of-00001.parquet converted to CSV, or
           the raw CSV files from the MMLU GitHub release.
    domain_prefix: ' The answer is:'  (same as OpenBookQA — factual QA)
    """
    dp = ' The answer is:'
    label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
    examples = []
    with open(path) as f:
        reader = csv.DictReader(f)
        # support both named-column CSVs and the headerless MMLU release format
        fieldnames = reader.fieldnames or []
        has_header = 'question' in fieldnames
        if not has_header:
            # headerless: col order is question, A, B, C, D, answer
            f.seek(0)
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 6:
                    continue
                question, a, b, c, d, ans = row[0], row[1], row[2], row[3], row[4], row[5]
                stem = question.strip()
                choices = [a.strip(), b.strip(), c.strip(), d.strip()]
                label = label_map.get(ans.strip().upper(), 0)
                opts = [_make_option(stem, ' ' + ch, dp) for ch in choices]
                examples.append({'options': opts, 'label': label})
        else:
            for row in reader:
                stem = row['question'].strip()
                choices = [row['A'].strip(), row['B'].strip(),
                           row['C'].strip(), row['D'].strip()]
                label = label_map.get(row['answer'].strip().upper(), 0)
                opts = [_make_option(stem, ' ' + ch, dp) for ch in choices]
                examples.append({'options': opts, 'label': label})
    return examples


LOADERS = {
    'storycloze':       load_storycloze,
    'hellaswag':        load_hellaswag,
    'boolq':            load_boolq,
    'rocstories':       load_rocstories,
    'copa':             load_copa,
    'openbookqa':       load_obqa,
    'paraphrased':      load_paraphrased,
    'mmlu_economics':   load_mmlu_economics,
}
