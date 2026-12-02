# Natural Language Processing (NLP) Lab Practicals

Complete practical manual containing all eight experiments, with aim, theory, algorithm, pseudocode, full Python code and conclusion. Every program is self-contained and can be copied into Google Colab or Jupyter Notebook.

## How to run

- Google Colab: create a new notebook and copy each Python code block into a cell in the listed order.
- Jupyter Notebook: create a Python notebook and follow the same steps. Run `%pip` setup cells in the notebook, not in a normal Python script.
- Python 3.10–3.12 recommended. Internet access is required for experiments 2, 6 and 8. No GPU is needed.
- Each practical can be run independently.

## Table of contents

1. [Ambiguity Resolution](#1-ambiguity-resolution)
2. [Tokenization POS and NER](#2-tokenization-pos-and-ner)
3. [Morphological Parser using FST](#3-morphological-parser-using-fst)
4. [Bigram and Trigram Language Model](#4-bigram-and-trigram-language-model)
5. [Lesk Word Sense Disambiguation](#5-lesk-word-sense-disambiguation)
6. [Semantic Roles using Dependency Parsing](#6-semantic-roles-using-dependency-parsing)
7. [TextRank News Summarization](#7-textrank-news-summarization)
8. [IMDb Sentiment Classification](#8-imdb-sentiment-classification)

---

## 1. Ambiguity Resolution

### Aim

Identify lexical, syntactic and semantic ambiguity and resolve each using contextual rules and a statistical classifier.

### Theory

Lexical ambiguity occurs when a word has multiple meanings, such as bank (financial institution or river edge). Syntactic ambiguity occurs when a sentence has multiple grammatical structures, such as whether a telescope is used by the observer or carried by the man. Semantic ambiguity occurs when an interpretation changes even when the syntax is fixed, such as whether every student reads the same book. Rule-based methods use explicit context cues. Multinomial Naive Bayes estimates the likelihood of context words for each interpretation; add-one smoothing avoids zero probabilities and logarithms avoid numerical underflow. The example assumes equal class priors and a known ambiguity type.

### Algorithm

1. Define ambiguous sentences and labeled context examples.
2. Count words for each possible interpretation.
3. Use context keywords to choose a rule-based interpretation.
4. Compute smoothed log likelihood for each class using the context words.
5. Choose the highest-scoring class and print both decisions.

### Pseudocode

```text
FOR each ambiguity type
    READ sentence and context
    rule_label = apply keyword rule
    FOR each possible interpretation
        score = sum of log(smoothed word probabilities)
    statistical_label = interpretation with highest score
    PRINT both labels
END FOR
```

### Python code

```python
from collections import Counter
import math

examples = {
    'lexical': ('bank', {'finance': ['money loan bank', 'deposit cash bank'], 'river': ['river water bank', 'fish shore bank']}),
    'syntactic': ('I saw the man with a telescope', {'instrument': ['saw using telescope', 'observed through telescope'], 'modifier': ['man carrying telescope', 'man holding telescope']}),
    'semantic': ('Every student read a book', {'shared': ['same book everyone', 'one common book'], 'different': ['different books each', 'individual book choice']})
}

def predict(context, training):
    counts = {label: Counter(' '.join(rows).split()) for label, rows in training.items()}
    vocab = set().union(*(set(c) for c in counts.values()))
    scores = {label: sum(math.log((c[w]+1)/(sum(c.values())+len(vocab))) for w in context.split() if w in vocab) for label,c in counts.items()}
    return max(scores, key=scores.get)

cases = [('lexical','deposit money'), ('syntactic','using telescope'), ('semantic','same book')]
for kind, context in cases:
    sentence, training = examples[kind]
    rule = {'lexical': 'finance' if 'money' in context else 'river',
            'syntactic': 'instrument' if 'using' in context else 'modifier',
            'semantic': 'shared' if 'same' in context else 'different'}[kind]
    print(kind, ':', sentence, '| context:', context)
    print('Rule:', rule, '| Statistical:', predict(context, training))
```

### Output (verified)

```text
lexical : bank | context: deposit money
Rule: finance | Statistical: finance
syntactic : I saw the man with a telescope | context: using telescope
Rule: instrument | Statistical: instrument
semantic : Every student read a book | context: same book
Rule: shared | Statistical: shared
```

### Conclusion

The program demonstrates how contextual clues and word probabilities can resolve three kinds of ambiguity in controlled examples. It does not automatically detect every ambiguity in arbitrary text.

---

## 2. Tokenization POS and NER

### Aim

Implement tokenization, part-of-speech tagging and named entity recognition using spaCy.

### Theory

Tokenization divides text into individual words and punctuation. POS tagging assigns grammatical labels such as NOUN, VERB and PROPN. Named entity recognition identifies spans referring to people, places, organizations and dates. spaCy uses a trained English pipeline to predict these annotations from context. For example, India can be tagged as a proper noun and recognized as a geopolitical entity (GPE).

### Algorithm

1. Install spaCy and download its English model.
2. Load the trained model.
3. Pass the input sentence to the pipeline.
4. Print each token and its POS label.
5. Print each recognized entity and its category.

### Pseudocode

```text
LOAD English NLP model
READ sentence
doc = process(sentence)
FOR each token in doc
    PRINT token text and POS
FOR each entity in doc
    PRINT entity text and label
```

### Python code

**Cell 1 — Install dependencies**

```python
%pip install -q spacy
import sys, subprocess
subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
```

**Cell 2 — Main program**

```python
import spacy
nlp = spacy.load('en_core_web_sm')
doc = nlp('Barack Obama visited India on Monday.')
print('Tokens and POS:')
for token in doc:
    print(token.text, token.pos_)
print('Named entities:')
for ent in doc.ents:
    print(ent.text, ent.label_)
```

### Expected output

```text
Tokens and POS labels, followed by recognized entities (such as India — GPE).
```

External model or dataset required; full execution was not verified.

### Conclusion

The program is designed to produce tokens, grammatical categories and named entities in a single NLP pipeline. Results depend on the trained model.

---

## 3. Morphological Parser using FST

### Aim

Implement a finite-state transducer that analyzes English plural nouns and verb conjugations.

### Theory

Morphology studies word structure, including stems and grammatical endings. A finite-state transducer (FST) reads symbols, moves between states and produces output. Here a finite lexicon is compiled into a trie-shaped subsequential transducer: transitions consume characters and accepting states emit the stem and grammatical tags. For example, cities maps to city+N+PL and went maps to go+V+PAST. N means noun, V means verb, PL means plural, SG means singular, 3SG means third-person singular, and PROG means progressive.

### Algorithm

1. Create a mapping of surface forms to morphological analyses.
2. Start at state zero for each word.
3. Create or reuse a transition for each character.
4. Store the analysis at the accepting state.
5. Traverse transitions for an input word and return its analysis or Unknown word.

### Pseudocode

```text
FOR each word and analysis in lexicon
    state = 0
    FOR each character
        state = create or reuse transition(state, character)
    STORE analysis at state
READ input word
TRAVERSE its character transitions
RETURN final output if accepted, otherwise Unknown word
```

### Python code

```python
# Each dictionary entry is a surface form and its analysis.
forms = {'cat':'cat+N+SG', 'cats':'cat+N+PL', 'city':'city+N+SG',
         'cities':'city+N+PL', 'walk':'walk+V+BASE', 'walks':'walk+V+3SG',
         'walked':'walk+V+PAST', 'walking':'walk+V+PROG', 'went':'go+V+PAST'}
transitions, outputs = {}, {}
next_state = 1
for word, analysis in forms.items():
    state = 0
    for char in word:
        key = (state, char)
        if key not in transitions:
            transitions[key] = next_state
            next_state += 1
        state = transitions[key]
    outputs[state] = analysis

def parse(word):
    state = 0
    for char in word.lower():
        if (state, char) not in transitions:
            return 'Unknown word'
        state = transitions[state, char]
    return outputs.get(state, 'Unknown word')

for word in ['cats','cities','walked','walking','went','dogs']:
    print(word, '->', parse(word))
assert parse('cities') == 'city+N+PL'
```

### Output (verified)

```text
cats -> cat+N+PL
cities -> city+N+PL
walked -> walk+V+PAST
walking -> walk+V+PROG
went -> go+V+PAST
dogs -> Unknown word
```

### Conclusion

The transducer recognizes regular and irregular forms in its finite lexicon. Unlisted words are rejected; a broader morphological analyzer would need productive affix rules or a larger lexicon.

---

## 4. Bigram and Trigram Language Model

### Aim

Build bigram and trigram language models for next-word prediction and evaluate them on unseen sentences.

### Theory

An n-gram is a sequence of n tokens. A bigram model predicts a word using one preceding token; a trigram uses two. Conditional probability is estimated from counts. With add-one smoothing, P(w|h) = (count(h,w)+1)/(count(h)+V), where V is vocabulary size. Perplexity is exp(mean negative log probability); lower is better. Accuracy measures the fraction of correct next-token predictions. Start, end and unknown tokens handle sentence boundaries and unseen words.

### Algorithm

1. Create separate training and test sentences.
2. Build a vocabulary and generate context/next-word pairs.
3. Count occurrences for bigrams and trigrams separately.
4. Predict the most frequent next word for a context.
5. Calculate smoothed probabilities, perplexity and accuracy on test sentences.

### Pseudocode

```text
FOR n in [2, 3]
    BUILD n-gram counts from training sentences
    FOR each context and actual word in test data
        PREDICT highest-count word
        ACCUMULATE negative log smoothed probability
        COUNT correct predictions
    PRINT prediction, perplexity and accuracy
```

### Python code

```python
from collections import Counter, defaultdict
import math

train = ['i like natural language processing', 'i like machine learning',
         'we study natural language processing', 'we study machine learning']
test = ['i study machine learning', 'we like natural language processing']
vocab = set(' '.join(train).split()) | {'<END>', '<UNK>'}

def grams(sentence, n):
    words = ['<START>']*(n-1) + [w if w in vocab else '<UNK>' for w in sentence.split()] + ['<END>']
    return [(tuple(words[i:i+n-1]), words[i+n-1]) for i in range(len(words)-n+1)]

for n in [2, 3]:
    model = defaultdict(Counter)
    for sentence in train:
        for context, word in grams(sentence,n):
            model[context][word] += 1
    def predict(context):
        return max(sorted(vocab), key=lambda w: model[context][w])
    loss = correct = total = 0
    for sentence in test:
        for context, word in grams(sentence,n):
            prob = (model[context][word]+1)/(sum(model[context].values())+len(vocab))
            loss -= math.log(prob)
            correct += predict(context) == word
            total += 1
    context = tuple(['i','like'][-(n-1):])
    print(n, 'gram prediction:', predict(context))
    print('Perplexity:', round(math.exp(loss/total),2), 'Accuracy:', round(correct/total,2))
```

### Output (verified)

```text
2 gram prediction: machine
Perplexity: 5.85 Accuracy: 0.64
3 gram prediction: machine
Perplexity: 6.83 Accuracy: 0.55
```

### Conclusion

Both models predict words and are evaluated on separate sentences. The tiny corpus is illustrative; it does not establish which model is better on real-world text.

---

## 5. Lesk Word Sense Disambiguation

### Aim

Resolve the intended meaning of an ambiguous word using the simplified Lesk algorithm.

### Theory

Word sense disambiguation selects a meaning based on surrounding words. Simplified Lesk compares context words with the gloss (definition or descriptive words) of each possible sense. The sense with the largest overlap is selected. This implementation uses a small built-in glossary for bank rather than WordNet. Ties and zero overlaps are marked unresolved.

### Algorithm

1. Define possible meanings and their glosses.
2. Lowercase and tokenize the sentence and glosses.
3. Remove the ambiguous target word from the context.
4. Count shared words for each sense.
5. Return the unique highest-scoring sense or Unresolved.

### Pseudocode

```text
READ sentence
context = set of context words excluding target
FOR each sense
    score = size of intersection(context, gloss words)
IF unique highest score is positive
    RETURN best sense
ELSE
    RETURN Unresolved
```

### Python code

```python
import re
senses = {'financial bank': 'money deposit loan account finance',
          'river bank': 'river water shore land stream'}
def words(text):
    return set(re.findall(r'[a-z]+', text.lower()))
def lesk(sentence):
    context = words(sentence) - {'bank'}
    scores = {sense: len(context & words(gloss)) for sense,gloss in senses.items()}
    best = max(scores.values())
    winners = [sense for sense,score in scores.items() if score == best]
    return winners[0] if best and len(winners)==1 else 'Unresolved'
for sentence in ['I deposit money at the bank.', 'We sat on the bank near the river water.']:
    print(sentence, '->', lesk(sentence))
assert lesk('bank money') == 'financial bank'
```

### Output (verified)

```text
I deposit money at the bank. -> financial bank
We sat on the bank near the river water. -> river bank
```

### Conclusion

The example resolves financial and geographical meanings of bank using context overlap. Its accuracy depends on the quality and coverage of the glosses.

---

## 6. Semantic Roles using Dependency Parsing

### Aim

Identify the agent, patient and instrument in a sentence using actual dependency parsing, and display the dependency relationships between words.

### Theory

Dependency parsing finds grammatical relationships between words in a sentence. Each token has a dependency label and a head (the word it depends on). The main verb is usually the ROOT of the dependency tree. spaCy's trained English parser predicts these relationships automatically.

| Dependency | Meaning | Example role |
|---|---|---|
| `ROOT` | Main verb | cut |
| `nsubj` | Nominal subject | Agent in active voice |
| `dobj` / `obj` | Direct object | Patient |
| `prep` | Prepositional modifier | with |
| `pobj` | Object of a preposition | Instrument after with |
| `nsubjpass` | Passive subject | Patient in passive voice |
| `agent` | Passive by-phrase | Introduces the agent |

In “The chef cut the bread with a knife”, chef performs the action, bread receives the action and knife is the instrument. The program uses `token.dep_`, `token.head` and `token.children` to inspect the predicted dependency tree. It also displays the tree using spaCy's displaCy visualizer. Semantic roles are inferred with simple grammatical rules; dependency labels alone do not always determine semantic roles.

### Algorithm

1. Load spaCy's trained English model containing the dependency parser.
2. Parse the input sentence and locate the ROOT verb.
3. Print each token, its dependency label and its head word.
4. Examine the children of the ROOT verb.
5. Identify active subjects as agents and direct objects as patients.
6. For passive sentences, identify passive subjects as patients and the object of the by-phrase as the agent.
7. Identify the object of a verb-attached with-phrase as a candidate instrument.
8. Print the roles and visualize the dependency tree.

### Pseudocode

```text
LOAD trained English dependency parser
PARSE sentence
FIND ROOT verb
FOR each token in sentence
    PRINT token, dependency label, head
FOR each child of ROOT
    IF dependency is nsubj: SET agent
    ELSE IF dependency is dobj, obj or nsubjpass: SET patient
    ELSE IF dependency is agent: FIND object of by-phrase
    ELSE IF dependency is prep and word is with: FIND instrument
PRINT agent, patient, instrument
DISPLAY dependency tree
```

### Python code

**Cell 1 — Install dependencies (run once)**

```python
%pip install -q spacy
import sys, subprocess
subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
```

**Cell 2 — Main program**

```python
import spacy
from spacy import displacy

nlp = spacy.load("en_core_web_sm")
sentence = "The chef cut the bread with a knife."
doc = nlp(sentence)

# Display actual dependency relationships
print(f"{'Word':<12} {'Dependency':<15} Head")
for token in doc:
    print(f"{token.text:<12} {token.dep_:<15} {token.head.text}")

# Find the root verb and extract roles from its children
root = next(token for token in doc if token.dep_ == "ROOT")
agent = patient = instrument = "Not found"

for child in root.children:
    if child.dep_ == "nsubj":
        agent = child.text
    elif child.dep_ in ("dobj", "obj", "nsubjpass"):
        patient = child.text
    elif child.dep_ == "agent" or (
        child.dep_ == "prep" and child.lower_ == "by"
    ):
        for obj in child.children:
            if obj.dep_ == "pobj":
                agent = obj.text
    elif child.dep_ == "prep" and child.lower_ == "with":
        for obj in child.children:
            if obj.dep_ == "pobj":
                instrument = obj.text

print("\nSemantic Roles:")
print("Agent:", agent)
print("Patient:", patient)
print("Instrument:", instrument)

# Visualize the dependency tree in Colab or Jupyter
displacy.render(doc, style="dep", jupyter=True)
```

### Expected output

```text
Word         Dependency      Head
The          det             chef
chef         nsubj           cut
cut          ROOT            cut
the          det             bread
bread        dobj            cut
with         prep            cut
a            det             knife
knife        pobj            with
.            punct           cut

Semantic Roles:
Agent: chef
Patient: bread
Instrument: knife
```

A graphical dependency tree is also displayed below the output. Dependency predictions can vary with model version. Try the passive sentence `The bread was cut by the chef with a knife.` to explore passive voice.

The code has been syntax checked and the role extraction logic tested using explicitly annotated dependency trees. The trained model download and end-to-end visualization could not be verified in this environment.

### Conclusion

The experiment demonstrates actual dependency parsing by identifying word-to-head relationships, displaying a dependency tree and extracting semantic roles from grammatical dependencies. The rules are suitable for simple active and passive sentences, but a with-phrase may express accompaniment rather than an instrument in other contexts.

---

## 7. TextRank News Summarization

### Aim

Generate an extractive news summary using TextRank.

### Theory

Extractive summarization selects important original sentences instead of generating new sentences. TextRank represents sentences as graph nodes and connects them using similarity scores. This example removes common stop words and builds word-frequency vectors. Cosine similarity is the dot product divided by the product of vector lengths. PageRank-style iterations distribute importance through graph edges, with damping factor 0.85. The highest-ranked sentences are returned in their original order.

### Algorithm

1. Split the news article into sentences.
2. Tokenize and remove selected stop words.
3. Create word-frequency vectors for each sentence.
4. Calculate pairwise cosine similarity to build a weighted graph.
5. Iteratively update sentence scores using PageRank.
6. Select the top two sentences and restore their original order.

### Pseudocode

```text
READ article
SPLIT into sentences
BUILD word-count vectors
COMPUTE pairwise cosine similarities
INITIALIZE equal sentence scores
REPEAT 50 times
    UPDATE scores using weighted PageRank
SELECT two highest-scoring sentences
SORT selected sentences by original position
PRINT summary
```

### Python code

```python
import re, math
from collections import Counter
article = ('The city opened a new public library. '
           'The library offers free books and study rooms. '
           'Students can use the library for research and study. '
           'The opening ceremony included music.')
sentences = re.split(r'(?<=[.!?])\s+', article)
stop = {'the','a','and','for','of','to','in','can'}
vectors = [Counter(w for w in re.findall(r'[a-z]+',s.lower()) if w not in stop) for s in sentences]
def similarity(a,b):
    dot = sum(a[w]*b[w] for w in a)
    norm = math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    return dot/norm if norm else 0
n = len(sentences)
graph = [[similarity(a,b) if i!=j else 0 for j,b in enumerate(vectors)] for i,a in enumerate(vectors)]
scores = [1/n]*n
for _ in range(50):
    scores = [0.15/n + 0.85*sum(scores[j]*(graph[j][i]/sum(graph[j]) if sum(graph[j]) else 1/n) for j in range(n)) for i in range(n)]
selected = sorted(sorted(range(n), key=lambda i:scores[i], reverse=True)[:2])
print('Summary:', ' '.join(sentences[i] for i in selected))
assert abs(sum(scores)-1)<1e-8
```

### Output (verified)

```text
Summary: The library offers free books and study rooms. Students can use the library for research and study.
```

### Conclusion

TextRank extracts central sentences from the sample news text without labeled training data. The example article is fictional and the summary quality depends on sentence similarity.

---

## 8. IMDb Sentiment Classification

### Aim

Train and evaluate a Naive Bayes classifier on IMDb movie reviews to predict positive or negative sentiment.

### Theory

Sentiment analysis classifies opinions expressed in text. IMDb contains labeled movie reviews, with 0 representing negative sentiment and 1 representing positive sentiment. CountVectorizer converts text into a bag-of-words feature matrix. Multinomial Naive Bayes estimates class probabilities using word counts. The model is fitted only on training data and evaluated on a separate test split. Accuracy is correct predictions divided by total predictions; precision, recall and F1 provide additional evaluation.

### Algorithm

1. Install datasets and scikit-learn.
2. Download IMDb and select reproducible shuffled training and test subsets.
3. Create a CountVectorizer and Multinomial Naive Bayes pipeline.
4. Fit the pipeline on training reviews and labels.
5. Predict labels for held-out test reviews.
6. Print accuracy, classification report and predictions for new reviews.

### Pseudocode

```text
LOAD IMDb dataset
SELECT 4000 training and 1000 test reviews
CREATE vectorizer and Naive Bayes pipeline
TRAIN pipeline on training text and labels
PREDICT test labels
PRINT accuracy and classification report
PREDICT sentiment for new reviews
```

### Python code

**Cell 1 — Install dependencies**

```python
%pip install -q datasets scikit-learn
```

**Cell 2 — Main program**

```python
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

data = load_dataset('stanfordnlp/imdb')
train = data['train'].shuffle(seed=42).select(range(4000))
test = data['test'].shuffle(seed=42).select(range(1000))
model = make_pipeline(CountVectorizer(max_features=10000, stop_words='english'), MultinomialNB())
model.fit(train['text'], train['label'])
predictions = model.predict(test['text'])
print('Accuracy:', accuracy_score(test['label'], predictions))
print(classification_report(test['label'], predictions, target_names=['Negative','Positive'], zero_division=0))
for review in ['I loved this wonderful movie.', 'This film was boring and terrible.']:
    print(review, '->', ['Negative','Positive'][model.predict([review])[0]])
```

### Expected output

```text
Test accuracy, per-class precision/recall/F1 and predicted sentiment for the two sample reviews.
```

External model or dataset required; full execution was not verified.

### Conclusion

This experiment is designed to train a lightweight supervised sentiment classifier on real IMDb data. Actual accuracy must be obtained by running the dataset-dependent code; it is not claimed in advance.

---

## Validation and limitations

All eight code sections passed Python syntax checks (notebook magic commands excluded). Experiments 1, 3, 4, 5, 7 executed successfully in the available Python runtime. Experiments 2, 6 and 8 require external downloads and were not end-to-end tested. Neither the Colab nor Jupyter interface was directly tested. Small teaching datasets and limited rules are used for clarity.

## Upload to GitHub

Save this file as `README.md` at the root of your repository. GitHub automatically renders its headings and code blocks. No ZIP or separate notebooks are required.
