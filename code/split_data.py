from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

test_ratio = 0.2

text = []
label = []

with open('../data/database.prep', encoding='utf-8') as f:
    for line in f:
        words = line.strip().split()
        label.append(words[0])
        text.append(' '.join(words[1:]))

X_train, X_test, y_train, y_test = train_test_split(text, label, test_size=test_ratio, random_state=42)

with open('../data/train.txt', 'w', encoding='utf-8') as fp:
    for x, y in zip(X_train, y_train):
        fp.write('{} {}\n'.format(y, x))
        
with open('../data/test.txt', 'w', encoding='utf-8') as fp:
    for x, y in zip(X_test, y_test):
        fp.write('{} {}\n'.format(y, x))
        
label_encoder = LabelEncoder()
label_encoder.fit(y_train)

pickle.dump(label_encoder, open('../models/encoder.pkl', 'wb'))

def load_train_data():
    return X_train, label_encoder.transform(y_train)

def load_test_data():
    return X_test, label_encoder.transform(y_test)
        