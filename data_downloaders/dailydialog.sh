python - <<'EOF'
import json
import csv

with open('data/dailydialog/dialogues.json') as f:
    dialogues = json.load(f)

test_dialogues = [d for d in dialogues if d['data_split'] in ('test', 'validation')]

with open('data/dailydialog/test.csv', 'w', newline='') as out:
    writer = csv.writer(out)
    writer.writerow(['context', 'response'])
    for d in test_dialogues:
        utterances = [t['utterance'] for t in d['turns']]
        for i in range(1, len(utterances)):
            context  = ' '.join(utterances[:i])
            response = utterances[i]
            writer.writerow([context, response])

print(f'Saved {len(test_dialogues)} dialogues to data/dailydialog/test.csv')
EOF
