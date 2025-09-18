from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score
import pickle
import time

from split_data import load_train_data, load_test_data

X_train, y_train = load_train_data()
X_test, y_test = load_test_data()

start_time = time.time()
text_clf = Pipeline([('vect', CountVectorizer(ngram_range=(1,1),
                                             max_df=0.8,
                                             max_features=None)), 
                     ('tfidf', TfidfTransformer()),
                     ('clf', SVC(gamma='scale'))
                    ])
text_clf = text_clf.fit(X_train, y_train)

train_time = time.time() - start_time
print('SVM: ', train_time, 'seconds.')

# Đánh giá mô hình trên tập kiểm tra
y_pred = text_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print('KNN cosine:', accuracy)

# Save model
pickle.dump(text_clf, open("../models/svm.pkl", 'wb'))