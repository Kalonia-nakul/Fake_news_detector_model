import pandas 
import numpy 

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score , classification_report
from sklearn.model_selection import train_test_split

df = pandas.read_csv("WELFake_Dataset.csv" , on_bad_lines='skip')

df = df.dropna()
df_clean = df[df['label'].isin([0, 1])]

df['content'] = df['title'] + " " + df['text']

x = df['content']
y = df['label']

x_train , x_test , y_train , y_test = train_test_split(x , y , test_size=0.1 , random_state=42)

vectorizer = TfidfVectorizer(stop_words='english' , max_df=0.7)
x_train_vec = vectorizer.fit_transform(x_train)
x_test_vec = vectorizer.transform(x_test)

model = MultinomialNB()
model.fit(x_train_vec, y_train)

y_pred = model.predict(x_test_vec)


print("accuracy : " , accuracy_score(y_test , y_pred))
print("\nClassification Report : \n" , classification_report(y_test , y_pred))

