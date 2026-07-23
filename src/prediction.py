import pandas as pd
from src.train import featuresAddOn
import joblib

review=input("ENTER THE REVIEW: ")
X=pd.DataFrame({'review':[review]})

X_with_feat=featuresAddOn(X)

preprocessor=joblib.load('./model/preprocessor.pkl')
model=joblib.load('./model/model.pkl')

X_trans=preprocessor.transform(X_with_feat)
pred=model.predict(X_trans)

if pred[0]==1:
    print("THE REVIEW IS FAKE!!!")
else:
    print("THE REVIEW IS GENUINE!!!")