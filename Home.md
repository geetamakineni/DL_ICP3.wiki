Welcome to the DL_ICP3 wiki!

TEAM-2:

MEMBER-2: GEETANJALI MAKINENI-16290659- CLASS ID-13


MEMBER-1: AKHIL TEJA KANUGOLU-16297766- CLASS ID-11

Objective:
Types of ANNs and Recurrent Neural Network.

Requirements:
Google Colab,
PyCharm IDE or Jupyter Notebook

**Work Flow:**

**Task 1.**
In the code provided there are three mistake which stopsthe code from runningsuccessfully; find those mistakes and explain why they need to be corrected to be able to get the code run.

**Code:**
```
from keras.models import Sequential
from keras import layers
from keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split

df = pd.read_csv('imdb_master.csv',encoding='latin-1')
print(df.head())
# Dropping Unnecessary labelfrom dataset
df = df[df['label']!='unsup']
sentences = df['review'].values
y = df['label'].values


#tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)
#getting the vocabulary of data
sentences = tokenizer.texts_to_matrix(sentences)

le = preprocessing.LabelEncoder()
y = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(sentences, y, test_size=0.25, random_state=1000)

# Number of features
# print(input_dim)
model = Sequential()
model.add(layers.Dense(300,input_dim= 2000, activation='relu'))
model.add(layers.Dense(2, activation='sigmoid')) #changing number of neuron to 2 as we have only two labels Pos and Neg
model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['acc'])
history=model.fit(X_train,y_train, epochs=5, verbose=True, validation_data=(X_test,y_test), batch_size=256)
test_loss, test_acc = model.evaluate(X_test, y_test)
print(test_acc)
```

**Output:**
![](https://github.com/geetamakineni/DL_ICP3/blob/master/Task1.PNG)

**Task 2.**
Add embedding layer to the model, did you experience any improvement?

**Code:**

```
from keras.models import Sequential
from keras import layers
from keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from keras.preprocessing.sequence import pad_sequences
from keras.layers import Embedding, Flatten

df = pd.read_csv('imdb_master.csv',encoding='latin-1')
print(df.head())
df = df[df['label']!='unsup'] #Dropping Unnecessary labelfrom dataset
sentences = df['review'].values
y = df['label'].values

le = preprocessing.LabelEncoder()
y = le.fit_transform(y)

#tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)

#tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)
max_review_len = max([len(s.split()) for s in sentences])
vocab_size = len(tokenizer.word_index)+1
X_train, X_test, y_train, y_test = train_test_split(sentences, y, test_size=0.25, random_state=1000)
X_train_tokens = tokenizer.texts_to_sequences(X_train)
X_test_tokens = tokenizer.texts_to_sequences(X_test)
padded_train = pad_sequences(X_train_tokens,maxlen=max_review_len)
paded_test = pad_sequences(X_test_tokens,maxlen=max_review_len)

model = Sequential()
model.add(Embedding(vocab_size, 50, input_length=max_review_len))
model.add(Flatten())
model.add(layers.Dense(300, activation='relu'))
model.add(layers.Dense(1, activation='sigmoid')) #changing number of neuron to 2 as we have only two labels Pos and Neg
model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['acc'])
history=model.fit(padded_train,y_train, epochs=5, verbose=True, validation_data=(paded_test,y_test), batch_size=256)

test_loss, test_acc = model.evaluate(paded_test, y_test)
print(test_acc)

```
**Output:**
![](https://github.com/geetamakineni/DL_ICP3/blob/master/Task2.PNG)



**Task 3.**
Apply the code on 20_newsgroup data set we worked in the previous classesfromsklearn.datasets importfetch_20newsgroupsnewsgroups_train =fetch_20newsgroups(subset='train', shuffle=True, categories=categories,)

**Code:**
```
from keras.models import Sequential
from keras import layers
from keras.preprocessing.text import Tokenizer
import pandas as pd
from sklearn import preprocessing
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from keras.preprocessing.sequence import pad_sequences
from keras.layers import Embedding, Flatten
cats = ['alt.atheism', 'sci.space']
df = fetch_20newsgroups(subset='train', shuffle=True, categories=cats)
sentences=df.data
y=df.target


le = preprocessing.LabelEncoder()
y = le.fit_transform(y)

#tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)

#tokenizing data
tokenizer = Tokenizer(num_words=2000)
tokenizer.fit_on_texts(sentences)
max_review_len = max([len(s.split()) for s in sentences])
vocab_size = len(tokenizer.word_index)+1
X_train, X_test, y_train, y_test = train_test_split(sentences, y, test_size=0.25, random_state=1000)
X_train_tokens = tokenizer.texts_to_sequences(X_train)
X_test_tokens = tokenizer.texts_to_sequences(X_test)
padded_train = pad_sequences(X_train_tokens,maxlen=max_review_len)
paded_test = pad_sequences(X_test_tokens,maxlen=max_review_len)

model = Sequential()
model.add(Embedding(vocab_size, 50, input_length=max_review_len))
model.add(Flatten())
model.add(layers.Dense(300, activation='relu'))
model.add(layers.Dense(1, activation='sigmoid')) #changing number of neuron to 2 as we have only two labels Pos and Neg
model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['acc'])
history=model.fit(padded_train,y_train, epochs=5, verbose=True, validation_data=(paded_test,y_test), batch_size=256)

test_loss, test_acc = model.evaluate(paded_test, y_test)
print(test_acc)
```

**Output:**

![](https://github.com/geetamakineni/DL_ICP3/blob/master/Task3.PNG)

**Task 4.**
Plot the loss and accuracy using history object

**Code:**
#Extend Above
```
plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()

```
**Output:**

![](https://github.com/geetamakineni/DL_ICP3/blob/master/Task4.PNG)

***Bonus question**

1.Predict over one sample of data and check what will bethe prediction for that.

**Code:**

```
x=model.predict_classes(paded_test[[4],:])
print("Actual Prediction",y_test[4],"Predicted Prediction",x)
```


**Output:**
![](https://github.com/geetamakineni/DL_ICP3/blob/master/Task5.PNG)

2.Plot loss and accuracy in Tensorboard.

**Code:**

```
from time import time
from keras.callbacks import TensorBoard
tensorboard = TensorBoard(log_dir="/content/drive/My Drive/Colab Notebooks/logs/{}".format(time()))
model.fit(padded_train,y_train,verbose=1,callbacks=[tensorboard], epochs=5)
from google.colab import drive
drive.mount('/content/drive')
```

**Output:**
![](https://github.com/geetamakineni/DL_ICP3/blob/master/Task6.PNG)



