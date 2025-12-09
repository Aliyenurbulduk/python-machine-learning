#karar ağacı yapısı bir komedyene gidip gitmek istemediğini bulmak için daha önceki karalarını kullanır ve sana bir ağaç yapısı oluşturur
import pandas as pd 
from sklearn.tree import DecisionTreeClassifier,plot_tree
import matplotlib.pyplot as plt
df=pd.read_csv("data2.csv")
print(df)
dN={"USA":1,"UK":0,"TR":2}
df["Nationality"]=df["Nationality"].map(dN)#csv dosyasının içindeki nationality verisini manuel olarak oluşturduğumuz sözlük ile değiştirdik
dGO=N={"YES":1,"NO":0}
df["Go"]=df["Go"].map(dGO)
features=["Age","Experience","Nationality","Rank"]
X=df[features]#veri komedyenin özellikleri
y=df["Go"]#tahmin gidip gitmeme
dtree=DecisionTreeClassifier()#karar ağacı yöntemiyle eğitileceğini söyledik
dtree=dtree.fit(X,y)#parametreleri verdik öğrenmesi için
#grfaik çizer
plt.figure(figsize=(15,9))
plot_tree(dtree,feature_names=features)#özellik isimleri
plt.show()
#oluşan tabloda özellik koşullara uyuyorsa sola dallanır 
#tablodaki gini değeri : 1 ve 0 arasında değer alır 0 olursa tüm cevaplar aynı türden 1 ise tamamen rastgele dağılmış yani sınıf çeşitliliğini ölçer
#karar ağacı her dallanmada en az gini değerine sahip dalı seçmek ister ve gini 0 oluncaya kadar karar ağacı devam edere

 #tahmin yapma
print(dtree.predict([40,10,7,1]))#yaşı 40 olan 10 yıllık tecrübesi olan 7 puanlık USA li bir komedyene gitmeli miyim


