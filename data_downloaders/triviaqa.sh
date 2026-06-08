mkdir -p data/triviaqa/
python - <<'EOF'
from datasets import load_dataset
import csv

print('Downloading TriviaQA (rc.wikipedia split)...')
ds = load_dataset('mandarjoshi/trivia_qa', 'rc.wikipedia', split='validation')

with open('data/triviaqa/dev.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['question', 'answer'])
    for ex in ds:
        # answers.value is a list of acceptable surface forms; use the first as gold
        answers = ex['answer']['aliases']
        if not answers:
            continue
        writer.writerow([ex['question'], answers[0]])

print(f'Saved {len(ds)} examples to data/triviaqa/dev.csv')
EOF
