import pandas as pd
from train import featuresAddOn
import joblib
import math

preprocessor=joblib.load('./model/preprocessor.pkl')
model=joblib.load('./model/model.pkl')

ch='y'
while ch in 'Yy':
    review=input("ENTER THE REVIEW: ")

    X=pd.DataFrame({'review':[review]})

    X_with_feat=featuresAddOn(X)

    X_trans=preprocessor.transform(X_with_feat)
    pred=model.predict(X_trans)

  
    decision_score=model.decision_function(X_trans)[0]
    conf_score=1 / (1 + math.exp(-decision_score))

    if pred[0]==1:
        confidence=conf_score
        print(f"THE REVIEW IS FAKE!!! (Confidence: {confidence * 100:.2f}%)")
    else:
        confidence=1 - conf_score
        print(f"THE REVIEW IS GENUINE!!! (Confidence: {confidence * 100:.2f}%)")

    ch=input("DO YOU WANT TO ENTER MORE (y/n)? : ")
