mkdir -p data/xsum/
python - <<'EOF'
from datasets import load_dataset
import csv

print('Downloading XSum...')
ds = load_dataset('EdinburghNLP/xsum', split='test')

with open('data/xsum/test.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['document', 'summary'])
    for ex in ds:
        writer.writerow([ex['document'], ex['summary']])

print(f'Saved {len(ds)} examples to data/xsum/test.csv')
EOF
