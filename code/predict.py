import pickle
from pre_processing import text_preprocess
from remove_stopwords import remove_stopwords

svm_model = pickle.load(open('../models/svm.pkl', 'rb'))
label_encoder = pickle.load(open('../models/encoder.pkl', 'rb'))

def predict(document):
    document = text_preprocess(document)
    document = remove_stopwords(document)
    
    label = svm_model.predict([document])
    
    print('Predicted label: ', label_encoder.inverse_transform(label))