#modelin performansını analiz etmek için kullanılır modelin yaptığı doğru ve yanlış seçimleri gösteren bir tablodur
import numpy as np
from sklearn import metrics
from matplotlib import pyplot as plt
actual=np.random.binomial(1,0.9,size=1000)#binom dağılımına göre rastgele veri üretir
predicted=np.random.binomial(1,0.9,size=1000)
#ilk argümanın 1 olması : ya 1 ya 0 olacak
#2. argüman verinin pozitif çıkma olasılığı
#3. argüman kaç tane veri olacağı
confusion_matrix=metrics.confusion_matrix(actual,predicted)
cm=metrics.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix,display_labels=[0,1])
#display_labels görünecek etiketler biz üstte 0 ve 1 vermiştik
cm.plot()#tablo oluşturduk
plt.show()#ekranda gösterme

Accuracy = metrics.accuracy_score(actual, predicted)
Precision = metrics.precision_score(actual, predicted)
Sensitivity = metrics.recall_score(actual, predicted)
Specificity = metrics.recall_score(actual, predicted, pos_label=0)
F1_score = metrics.f1_score(actual, predicted)

print(f"Accuracy: {Accuracy}")#genel doğruluğu test etmek için 
print(f"Precision:{Precision}")#örn kanser tespiti yapan bir model için hasta denilenlerin gerçekte yüzde kaçı hasta
print(f"Sensitivity:{Sensitivity}")#gerçekten hasta olan 100 kişi varsa model bunun yüzde kaçını yakalayabildi
print(f"Specificity:{Specificity}")#gerçekten sağlıklı olanların yüzde kaçına saağlıklı dedi sensitivity nin tam tersi
print(f"F1_score:{F1_score}")
#F1 scoru yüksekse makine hem doğru tahmin ediyor hem de önemli şeyleri kaçırmıyor 
#veriler çok dengesiz dağılımlaysa örn 95 tane evet 5 tane hayır varsa dengeli bir tahmin için F1 score kullanılabilir