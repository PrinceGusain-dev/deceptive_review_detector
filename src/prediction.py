import pandas as pd
from train import featuresAddOn
import joblib

test_data = [
        "!!! EXCLUSIVE DEAL !!! Go to DISCOUNTHUB.com now for a 50% discount code !!! Best quality items ever, free shipping included click today !!!",
        "Very good. Very nice. Very cheap. Very fast. Highly recommend this promo deal buy now.",
        "Amazing product! It changed my life completely. Best purchase of 2026. You must buy it now, no regrets at all!",
        "Super fast delivery and fantastic packaging. Item works like a charm. Use my coupon code SAVE20 for a massive discount!",
        "Wow wow wow! So happy with this. 10/10 stars. Click here to read more reviews and get a free bonus gift.",
        "Best ever! Go to bit.ly/fake-deal-link to claim your free reward right now!!!",
        "Wow amazing! Contact WhatsApp +123456789 for cheap wholesale replica items.",
        "Very cheap. Legit seller. Fast delivery. Buy it here 100% working.",
        "++++ GREAT PRODUCT CHIP PRICE FAST SHIPPING ++++",
        "Check my pinned comment for a huge 75% off promo code coupon!",
        "DO NOT BUY THIS PRODUCT!!! TOTAL SCAM!!! CHEAP TRASH!!! DISGUSTING CUSTOMER SERVICE!!! MY ORDER ARRIVED BROKEN AND THEY REFUSED A REFUND!!!",
        "Absolute waste of money. Do not trust this seller. Check out rival brand options instead, they are far superior and cheaper.",
        "Fake item! Warning to everyone, this does not match the description. Horrible experience, zero stars if possible.",
        "Scam alert!!! The website stole my credit card information. Dangerous product, stay far away from this trash.",
        "Terrible quality. Broke within five minutes of opening the box. Avoid like the plague.",

        "I've been using this coffee maker every single morning for the past three weeks. The interface is intuitive, and the timer feature works flawlessly.",
        "The battery life easily lasts me two full days, which is a massive upgrade from my old phone. The screen is gorgeous, though the camera bump is a bit annoying.",
        "The software update version 4.2 broke the Bluetooth connectivity on my device. It connects for about 5 minutes and then drops completely.",
        "I wanted to love this jacket, but the sizing is completely off. I ordered a Medium based on their chart, but it fits like an Extra Large.",
        "The food was so incredibly delicious that we got to enjoy staring at the empty table for over an hour before it finally arrived. Fantastic.",
        "If you love paying $30 to starve while listening to blasting techno music, this is absolutely the perfect place for you.",
        "Are you kidding me?! The package arrived completely crushed, and the item inside was shattered!!! I am so incredibly furious right now!!!",
        "Worst customer service experience of my life. Period. I sat on hold for 45 minutes just to get hung up on.",
        "It literally exploded when I plugged it in. Scared my cat to death. DO NOT BUY unless you want a house fire.",
        "Terrible design... Who thought putting the power button right under the handle was a good idea? I accidentally turn it off constantly.",
        "I've been waiting three months for this to ship, and it finally arrives... broken. I am so deeply disappointed.",
        "I was skeptical at first, but wow. Just wow. It works perfectly. The negative reviews on here must be doing something wrong.",
        "LOVED IT! Best anniversary gift ever! My husband hasn't stopped using it since he opened the box.",
        "Stunning build quality, lightning-fast performance, and a beautiful screen. Easily 5/5 stars for me.",
        "Exactly what I was looking for! Fits like a glove and the color matches the pictures perfectly."
    ]
ch='y'
while ch in 'Yy':
    X=pd.DataFrame({'review':test_data})

    X_with_feat=featuresAddOn(X)

    preprocessor=joblib.load('./model/preprocessor.pkl')
    model=joblib.load('./model/model.pkl')

    X_trans=preprocessor.transform(X_with_feat)
    pred=model.predict(X_trans)

    print(f"Predictions for the test reviews: {pred}")
    print(f"probability: {model.decision_function(X_trans)}")
    # if pred[0]==1:
    #     print("THE REVIEW IS FAKE!!!")
    # else:
    #     print("THE REVIEW IS GENUINE!!!")
    ch=input('do you want to enter more: ')