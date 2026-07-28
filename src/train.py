from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import string
import re
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def featuresAddOn(X):
    X=X.copy()

    X['review_length'] = X['review'].str.split().str.len()

    punct_pattern = f"[{re.escape(string.punctuation)}]"
    X['punctuation_count'] = X['review'].str.count(punct_pattern)

    promotional_words = ["amazing","best","excellent","perfect","must","buy","recommended","awesome","fantastic","wonderful","superb","great","worth","guaranteed","premium"]
    X["promotional_words"] = (X["review"].str.lower().apply(lambda x: sum(word in x.split() for word in promotional_words)))

    X['capital_letters']=X['review'].str.findall(r'\b[A-Z0-9]+\b').str.len()

    return X


if __name__ == '__main__':
    data=pd.read_csv('./data/combined_data.csv')

    X=data.drop(['label','cat'],axis=1)
    y=data['label']

    preprocessor=ColumnTransformer(transformers=[
        ('text',TfidfVectorizer(stop_words='english',min_df=2,ngram_range=(1,2),lowercase=True),'review'),
        ('num',StandardScaler(),['review_length','punctuation_count','promotional_words','capital_letters'])
    ])

    x_processed=preprocessor.fit_transform(X)

    model=LinearSVC(max_iter=100,C=1)
    model.fit(x_processed,y)

    joblib.dump(model,'./model/model.pkl')
    joblib.dump(preprocessor,'./model/preprocessor.pkl')