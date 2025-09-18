import pickle
import time
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from split_data import load_train_data, load_test_data

start_time = time.time()
X_train, y_train = load_train_data()
X_test, y_test = load_test_data()

text_clf = Pipeline([('vect', CountVectorizer(ngram_range=(1,1),
                                             max_df=0.8,
                                             max_features=None)), 
                     ('tfidf', TfidfTransformer()), 
                     ('clf', MultinomialNB())
                    ])
text_clf = text_clf.fit(X_train, y_train)

train_time = time.time() - start_time
print('MNB: ', train_time, 'seconds.')

# Evaluate the accuracy on the test data
accuracy = text_clf.score(X_test, y_test)
print(f"Accuracy: {accuracy}")

pickle.dump(text_clf, open("../models/naive_bayes.pkl", "wb"))