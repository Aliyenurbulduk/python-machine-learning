#Grid Search
#kek pişirmek için ideal malzeme ve sıcaklık seçme
#tüm olalısıklıları deneyip en mantıklısını seçme 
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
iris=datasets.load_iris() #iris veri setini projeye dahil etme
x=iris["data"]
y=iris["target"]#datasetin içinde her sayı bir çiçekk türüne denk gelecek şekilde bir target var
logit=LogisticRegression(max_iter=1000)
logit.fit(x,y)
print(logit.score(x,y))
