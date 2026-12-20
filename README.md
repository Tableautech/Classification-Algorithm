# Classification-Algorithm
This is a python code for Logisitics Regression

## answer will be in yes or no, like loan will be approved or not, mail is spam or not spam, will be rain tomm or not

## when the output is categorical like yes or no , we used logistics regression/ classification problem,
## when the output is binary
## we ca have multinominal output as well , like more than two classes

### in logsitic regression we have a sigmoid cure , which show the realtion between x and y

### Bank data set problem:
## the person will tkae fd or not, the person will subscribe or not

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

bank_data= pd.read_excel('/content/bank-additional-full-1.xlsx')

bank_data

bank_data.shape

bank_data.info()

bank_data.isnull().sum()

bank_data.duplicated().any()

bank_data.duplicated().any()

bank_data.head(10)

bank_data.isnull().sum()

bank_data.describe().T

 #age - customers age
-#job - occupation of the person
- #marital - marital status
- #education - education level of the person
- #default - has credit in default or not
- #housing - has housing loan or not
- #loan - has personal loan or not
- #contact - type of communication used
- #month - month of last contact
- #day_of_week -  day of week of last contact
- #duration - duration of last contact in seconds
- #campaign - number of contacts during current campaign
- #pdays- days since previous campaign contact(999-- not previously contacted)
- #previous - number of contacts befire the current campaign
- #poutcomes - outcomes of previous marketing campaign
- #emp.var.rate- employment variation rate
- #cons.price.idx- consumer price index
- #cons.conf.idx- consumer confidence index
- #euribor3m- 3-month euribor interest rate
- #nr.employed- number of emplyees/employment indicator
- #y- target -- whether the customer has subscribed or not to term deposit (yes/no)

bank_data.describe(include='O').T

bank_data.isnull().sum()

bank_data.isnull().sum().sum()

## null values are very less we can drop them from the dataset

bank_data.dropna(inplace=True)

bank_data.isnull().sum().sum()

bank_data.duplicated().any()

bank_data.drop_duplicates(inplace=True)

for i  in bank_data:
  if bank_data[i].dtypes!='object':
    sns.boxplot(bank_data[i])
    plt.show()
    plt.title(i)

bank_data['cons.conf.idx'].value_counts()

outliers= ['duration','campaign', 'cons.conf.idx']

for i in outliers:
  q1= bank_data[i].quantile(0.25)
  q3= bank_data[i].quantile(0.75)
  iqr= q3-q1
  lb= q1-1.5*iqr
  ub= q3+1.5*iqr
  bank_data= bank_data[((bank_data[i]>lb)& (bank_data[i]<ub))]

iqr

bank_data.info()

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import *

## label encoding

bank_data

from sklearn.preprocessing import LabelEncoder

le= LabelEncoder()

bank_data.info()

for i in bank_data.columns:
  if bank_data[i].dtypes=='object':
    bank_data[i]= le.fit_transform(bank_data[i])

bank_data

model=LogisticRegression()

x= bank_data.drop('y', axis=1)

x.columns

y= bank_data['y']

y

x_train, x_test, y_train, y_test= train_test_split(x,y, test_size=0.2, random_state=21)

y_train

model.fit(x_train, y_train)

y_predict= model.predict(x_test)

y_predict





## for claissofication model evalaution w euse accuracy score

from sklearn.metrics import accuracy_score

accuracy_score(y_test, y_predict)

###among all the predictions , our model is predicitng correcty on 93 percent time

from sklearn.metrics import confusion_matrix

confusion_matrix(y_test, y_predict)

###[true negative,   false positive],
   ##    [ false negative,  true positve]

  ## true negaitve: predicted negative, it mean 0 was predicted , and 0 was actual
  ## false positive:  predicted positive, it mean 1 was preicted , 0 was actual
  ## false negative: preicted negative, it measn 0 was predicted , 1 was actual
  ## true positive: predicted positve, it mean 1 was predicted , 1 wa actual

## tn+tp/ tn+fp+fn+tp
## (6271+216)/(6271+216+94+346)

(6271+216)/(6271+216+94+346)  ## using confusion matrics accuracy score was defined

print(classification_report(y_test, y_predict))

y_test.value_counts()  ## this is my support on classification report

## precision is my how many model predicted correctly
## tp/tp+fp  ## out of precited how much correctly predicted so we take  ( total prediciton which icnudle correcte)
## tn/tp+fn

##array([[6271,   94],
  ##     [ 346,  216]])

(6271)/(6271+346)  ## tn/(tn+fn)== precision of 0

(216)/(216+94) ## tp/(tp+fp)== precision  of 1

## (tn fp
##(fn, tp)

### Recall- how many times out of all actuals positives did the model get right
## Actual negative: tn, fp
## tn/(tn+fp)
## actual positive: tp, fn
## tp/(tp+fn)

(6271)/(94+6271)

(216)/(216+346)

## f1 score-- harmonic mean of recall and precision

## hamromic mean= 2*(a*b)/a+b
## 2*(p*r)/p+r

## for class 0
2(0.95*0.99)/0.95+0.99

2*(0.95*0.99)/(0.95+0.99)  ## this is my f1 score for class 0

## this all metrics are suppotive metrics, we use accuracy score mostly

2*(0.70*0.38)/(0.70+0.38)  ## this is my f1 score for class 1































