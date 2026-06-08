mkdir -p data/squad/
python - <<'EOF'
from datasets import load_dataset
import csv

print('Downloading SQuAD...')
ds = load_dataset('rajpurkar/squad', split='validation')

with open('data/squad/dev.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['context', 'question', 'answer'])
    for ex in ds:
        writer.writerow([ex['context'], ex['question'], ex['answers']['text'][0]])

print(f'Saved {len(ds)} examples to data/squad/dev.csv')
EOF
