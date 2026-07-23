from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import string
import re
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,recall_score,f1_score,precision_score


data=pd.read_csv('./data/combined_data.csv')

X=data.drop(['label','cat'],axis=1)
y=data['label']

def featuresAddOn(X):
    X=X.copy()

    data['review_length'] = data['review'].str.split().str.len()

    punct_pattern = f"[{re.escape(string.punctuation)}]"
    data['punctuation_count'] = data['review'].str.count(punct_pattern)

    promotional_words = ["amazing","best","excellent","perfect","must","buy","recommended","awesome","fantastic","wonderful","superb","great","worth","guaranteed","premium"]
    data["promotional_words"] = (data["review"].str.lower().apply(lambda x: sum(word in x.split() for word in promotional_words)))

    data['capital_letters']=data['review'].str.findall(r'\b[A-Z0-9]+\b').str.len()

    return X


preprocessor=ColumnTransformer(transformers=[
    ('text',TfidfVectorizer(stop_words='english',min_df=2,ngram_range=(1,2),lowercase=True),'review'),
    ('num',StandardScaler(),['review_length','punctuation_count','promotional_words','capital_letters'])
])

x_processed=preprocessor.fit_transform(X)

model=SVC(C=10,kernel='linear',max_iter=5000)
model.fit(x_processed,y)

joblib.dump(model,'./model/model.pkl')
joblib.dump(preprocessor,'./model/preprocessor.pkl')