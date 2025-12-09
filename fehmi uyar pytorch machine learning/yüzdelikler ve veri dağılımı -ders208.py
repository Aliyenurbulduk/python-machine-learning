#Machine Learning Percentiles & Data Distribution & Normal Data Distribution
import numpy as np
import matplotlib.pyplot as plt

notes=[10,20,30,40,50,60,70,80,90,100]

print(f"Ortalama:{np.mean(notes)}")
print(f"25. yüzdelik(Q1):{np.percentile(notes,25)}")#percentile=verilerin kaçı 25 in altında
print(f"50. yüzdelik(Q2):{np.percentile(notes,50,interpolation="higher")}")#default olarak lower alıyor ama higher da yapabilirsin
print(f"75. yüzdelik(Q3):{np.percentile(notes,75)}")#heigher=verilerin yüzde kaçı belirtilen değerin üstünde
#interpolasyon=yüzdelik hesaplamaları genelde tam bir veri noktasına denk gelmediğinde iki veri arasında bir değer hesaplanır örn 6.5'inci veri


#senaryo2:elimizde yaş verisi var insanların yüzde kaçı verilen yaşa eşit ya da küçük 

ages = [18, 22, 24, 28, 30, 35, 40, 42, 50, 55, 60, 65, 70, 75, 80, 95]
print(f"Ortalama:{np.mean(notes)}")
print(f"25. yüzdelik(Q1):{np.percentile(ages,25)}")


result=np.random.uniform(0.0,5.0,250)#0 ile 5 arasında rastgele 250 tane sayı oluştur
print(result)#burda uniformun önemi tüm olasılıkları eşit dağıtması 
plt.hist(result,5)#verdiğimiz parametre verinin kaç aralığa bölüneceğini(kaç tane histogram çubuğu olacağını) söyler
plt.show()#hazırlanan grafiği ekrana basar


#senaryo3 normal data distrubition
#çan eğrisi olarak da bilinir
result2=np.random.normal(7.0,1.0,100)#7 değerlerin hangi değer etrafında yoğunlaşacağı
plt.hist(result2,100)#1 standart sapma 7 den ne kadar sapacağı yani verilerin çoğu 7 nin bir birim altında ya d aüstünde toplanır
plt.show()

