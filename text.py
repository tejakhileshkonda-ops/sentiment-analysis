
import pandas as pd
import re
import os

def parse(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            # FastText formatting: __label__2 is Positive (1), __label__1 is Negative (0)
            label = 1 if line.startswith('__label__2') else 0
            text = re.sub(r'__label__\d ', '', line).strip()
            
            # Use 'clean_text' and 'label' so it matches your src/ scripts perfectly
            rows.append({'clean_text': text, 'label': label})
    return rows

# Make sure data folder exists
os.makedirs('data', exist_ok=True)

print("Parsing data from data/train.ft.txt... Please wait.")
rows = parse('data/train.ft.txt')
df = pd.DataFrame(rows)

# Save to both file targets to prevent missing-file errors later
df.to_csv('data/reviews.csv', index=False)
df.to_csv('data/processed.csv', index=False)
print(f'Successfully saved {len(df)} rows to data/reviews.csv and data/processed.csv!')