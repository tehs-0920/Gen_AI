
# Embeddings Lab: TF-IDF vs BM25 vs Sentence-Transformers

This experiment compares three retrieval methods on 15 DSA course notes using 15 test questions.

## Files

- corpus.json: 15 DSA course notes.
- queries.json: 15 test questions and expected answers.
- compare.py: Main comparison program.
- requirements.txt: Required Python packages.

## Question Types

- Keyword: Uses words similar to the course notes.
- Paraphrase: Uses different words with the same meaning.
- Multilingual: Uses Telugu, Hindi or Hinglish.

## How to Run on macOS

1. Create a virtual environment.
2. Activate the environment.
3. Install dependencies.
4. Execute compare.py.

## Output

The program displays:
- Each question and its expected answer.
- The best matching note from each method.
- Whether each result is correct.
- Final correct-answer count for each method out of 15.

The first run downloads the Sentence-Transformer model.
