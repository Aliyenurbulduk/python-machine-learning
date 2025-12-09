# Machine Learning: Scatter Plot & Linear Regression
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats#lineer regresyon yapacak fonksiyon
import pandas as pd

#x=[5,7,8,7,2,19,2,9,4,11,12,9,6]
#y=[99,86,87,88,112,86,101,87,94,78]
x = np.random.normal(7.0, 1.0, 1000)
y = np.random.normal(19.0, 2.0, 1000)#y eksenine daha büyük bir standart sapma verdik bu y ekseninde dahaçok yayılım olacağı anlamına gelir

#plt.scatter(x, y)
#plt.show()

#lineer regression
#bağımsız bir değişken olan x ile bağımlı bir değişken olan y arasındaki doğrusal ilişkiyi modellemeye çalışır
#y=ax+b : x girdi ve bağımsız değiken , y çıktı x'e bağlıdır , b sabit değişkendir


#elimizdeki verilerin linner regresyonda kullanıp kullanılamayacağını anlamak için scipy kullanalım

a,b,r,p,std_err=stats.linregress(x,y)#a:eğim bunun negatif olması x ve y arasında ters bir orantı olduğunu gösterir , std_error:eğim tahmininin güvenilirliği 
#std_error küçükse tahminler tutarlı büyükse kararsız ve güvenilmez
#p: p küçükse gözlemlediğin sonuç büyük ihtimalle gerçektir ama büyükse tesadüfi olarak da gerçekleşmiş olabiilir
#p<0.05 İSE İLİŞKİ VARDIR AMA BÜYÜKSE TESADÜFİ OLABİLİR 
def myFunc(x):
    return a*x+b
my_model=list(map(myFunc,x))#mapin içindeki veriyi kullanabilmek için liste çevirdik
plt.scatter(x,y)
plt.plot(x,my_model)#my_model burda y eksenindeki değerler
plt.show()

#r(kolerasyon katayısı):
#değeri -1,1 arasındadır , 0 çıkarsa y ile x arasında ilişki yok 0 çıkarsa tahmin etmek için lineer regresion kullanamayız demektir
#+1 ise ikisi arasında olumlu bir ilişki var
#-1 ise negatif bir ilişki var yani x artarken y azalıyor gibi

speed=myFunc(10)#arabanın yaşı 10 olduğundaki hızı
print(speed)

df=pd.read_csv("student_scores.csv")
x2=df["Hours"]
y2=df["Scores"]
#üstteki x,y yerine x2,y2 koyarak aynı işlemleri yapabilirsin 