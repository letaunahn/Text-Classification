from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score
import pickle

from split_data import load_train_data, load_test_data

X_train, y_train = load_train_data()
X_test, y_test = load_test_data()

# Tạo pipeline gộp CountVectorizer, TfidfTransformer và KNN với độ đo cosine
text_clf = Pipeline([
    ('vect', CountVectorizer()),
    ('tfidf', TfidfTransformer()),
    ('clf', KNeighborsClassifier(n_neighbors=5, metric='cosine'))
])

# Huấn luyện mô hình trên tập huấn luyện
text_clf.fit(X_train, y_train)

# Đánh giá mô hình trên tập kiểm tra
y_pred = text_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print('KNN cosine:', accuracy)

pickle.dump(text_clf, open("../models/knn_cosine.pkl", 'wb'))

# Tạo pipeline gộp CountVectorizer, TfidfTransformer và KNN với độ đo euclide
text_clf = Pipeline([
    ('vect', CountVectorizer()),
    ('tfidf', TfidfTransformer()),
    ('clf', KNeighborsClassifier(n_neighbors=4, metric='euclidean'))
])

# Huấn luyện mô hình trên tập huấn luyện
text_clf.fit(X_train, y_train)

# Đánh giá mô hình trên tập kiểm tra
y_pred = text_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print('KNN euclide:', accuracy)

pickle.dump(text_clf, open("../models/knn_euclide.pkl", 'wb'))

