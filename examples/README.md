# Examples

This directory contains complete, working examples demonstrating various features of the BilingualEmbeddings framework.

## Running the Examples

Make sure you have installed the package first:

```bash
pip install -e .
```

Then run any example:

```bash
python examples/basic_usage.py
python examples/word_alignment.py
python examples/training_embeddings.py
python examples/evaluation.py
```

## Available Examples

### 1. basic_usage.py

**Description**: Demonstrates the fundamental operations of the framework.

**Topics covered:**
- Creating bilingual embeddings
- Loading embeddings and vocabularies
- Computing cross-lingual similarities
- Finding nearest neighbors
- Saving and loading models

**Best for**: Getting started with the framework

---

### 2. word_alignment.py

**Description**: Shows how to train and use word alignment models.

**Topics covered:**
- Creating parallel corpora
- Training statistical alignment models
- Aligning sentence pairs
- Getting alignment scores
- Saving and loading alignment models

**Best for**: Understanding word alignment functionality

---

### 3. training_embeddings.py

**Description**: Complete workflow for training bilingual embeddings.

**Topics covered:**
- Building vocabularies from corpora
- Training monolingual embeddings (Skip-gram)
- Learning cross-lingual projections
- Creating bilingual embedding spaces
- Testing translations

**Best for**: Learning how to train embeddings from scratch

---

### 4. evaluation.py

**Description**: Comprehensive evaluation of bilingual embeddings.

**Topics covered:**
- Dictionary induction (P@k metrics)
- Cross-lingual similarity computation
- Nearest neighbor analysis
- Similarity matrix visualization
- Multiple evaluation metrics

**Best for**: Understanding how to evaluate embedding quality

---

## Example Output

Each example includes detailed console output showing:
- Step-by-step progress
- Key statistics and metrics
- Sample results and translations
- Model information

## Extending the Examples

Feel free to modify these examples to:
- Use your own data
- Experiment with different parameters
- Add custom evaluation metrics
- Integrate with your workflows

## Sample Data

The examples use synthetic data for demonstration. For real applications:
1. Prepare your parallel corpus (aligned sentences)
2. Preprocess the text (tokenization, normalization)
3. Update file paths in the examples
4. Adjust parameters as needed

## Need Help?

- Check the [User Guide](../docs/USER_GUIDE.md)
- Read the [API Reference](../docs/API.md)
- Review the [Architecture Overview](../docs/ARCHITECTURE.md)
- Open an issue on GitHub

## Next Steps

After running these examples:
1. Try with your own data
2. Experiment with different model parameters
3. Implement custom evaluation metrics
4. Extend the framework with new features

Happy coding! 🚀
