# Datasets Folder

Place the following CSV files here **before** running `train_model.py`:

| File | Description |
|------|-------------|
| `Fake.csv` | Fake news articles (label → 0) |
| `True.csv` | Real news articles (label → 1) |
| `manual_testing.csv` | Original Kaggle manual test entries |
| `test_samples.csv` | **NEW** — mix of current real/fake news for batch processing test |

## Expected CSV Columns

The training script auto-detects text columns by looking for:
`title`, `text`, `content`, `article`

It will concatenate all recognised columns into a single input string.

## Recommended Dataset

Download from the [Kaggle Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset):
- `Fake.csv`  (~23 000 articles)
- `True.csv`  (~21 000 articles)

After downloading, place both files in this `datasets/` directory, then run:

```bash
python train_model.py
```
