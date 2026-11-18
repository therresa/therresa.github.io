from __future__ import division
from codecs import open
from collections import Counter, defaultdict
import math

def read_documents(doc_file):
    docs = []
    labels = []
    docs_id = []
    with open(doc_file, encoding='utf-8') as f:
        for line in f:
            words = line.strip().split()
            docs.append(words[3:])
            labels.append(words[1])
        return docs, labels

def train_nb(train_docs, train_labels):
    docs_in_class = Counter() # dictionary of class labels and their document counts
    words_in_class = defaultdict(Counter) # dictionary of class labels and their words : their counts
    vocab = set()

    # get the doc and word frequencies
    docs_in_class = Counter(train_labels)
    for doc, label in zip(train_docs, train_labels):
        words_in_class[label].update(doc)
        vocab.update(doc)

    # calculate prior probabilities
    priors = {}
    for label in docs_in_class:
        prior_prob = docs_in_class[label] / len(train_docs)
        priors[label] = prior_prob
        # print(f"Prior probability of class {label}: {prior_prob}")

    # calculate likelihood probabilities
    total_words = {}
    likelihoods = defaultdict(dict)
    for label in words_in_class:
        total_class_words = sum(words_in_class[label].values())
        for word in vocab:
            likelihood_prob = (words_in_class[label][word] + 1) / (total_class_words + len(vocab))
            likelihoods[label][word] = likelihood_prob

    return {"priors": priors, 
            "likelihoods": likelihoods, 
            "vocab": vocab}

def score_doc_label(doc, label, model):    
    score = 0
    for word in doc:
        if word not in model["vocab"]:
            continue
        score += math.log(model["likelihoods"][label][word])
    score += math.log(model["priors"][label])
    
    return score

def classify_nb(doc, model):
    scores = {}
    for label in model["priors"]:
        scores[label] = score_doc_label(doc, label, model)

    return max(scores, key=scores.get)

def classify_documents(docs, model):
    sentiment_estimates = []
    for doc in docs: 
        sentiment_estimates.append(classify_nb(doc, model))
    return sentiment_estimates

def accuracy(true_labels, guessed_labels): 
    label_matches = sum(truth == guess for truth, guess in zip(true_labels, guessed_labels))
    # return label_matches / len(true_labels)
    for i in range(13, len(true_labels)):
        if (true_labels[i] != guessed_labels[i]):
            print(true_labels[i])
            print(guessed_labels[i])
            return i 

def main():
    all_docs, all_labels = read_documents('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn4\\SYDE572 assn4 file\\all_sentiment_shuffled.txt')
    split_point = int(0.80*len(all_docs))
    print(split_point)
    train_docs = all_docs[:split_point]
    train_labels = all_labels[:split_point]
    eval_docs = all_docs[split_point:]
    eval_labels = all_labels[split_point:]
    
    model = train_nb(train_docs, train_labels)

    # score = score_doc_label(['great'], 'neg', model)
    # print("Score for ['great'] in neg:", score)

    # unseen_doc = ['a', 'top-quality', 'performance']
    # score = score_doc_label(unseen_doc, 'neg', model)
    # print("Score for unseen words:", score)

    # sentiment_estimate = classify_nb(['bad'], model)
    # print("Sentiment for ['bad']:", sentiment_estimate)

    # unseen_doc = ['complete', 'and', 'utter', 'waste', 'of', 'time']
    # sentiment_estimate = classify_nb(unseen_doc, model)
    # print("Sentiment for unseen words:", sentiment_estimate)

    estimates = classify_documents(eval_docs, model)
    print(accuracy(eval_labels, estimates))
if __name__ == "__main__":
    main()