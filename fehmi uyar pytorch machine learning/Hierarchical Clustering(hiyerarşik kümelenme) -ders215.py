# Machine Learning: Hierarchical Clustering
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram,linkage
from sklearn.cluster import AgglomerativeClustering
x = np.array([4, 5, 10, 4, 3, 11, 14, 6, 10, 12])
y = np.array([21, 19, 24, 17, 16, 25, 24, 22, 21, 21])

plt.scatter(x, y)
#plt.show()
data=list(zip(x,y))#zip ile ikili tuple haline getirir (4,21) gibi 
linkaged_data=linkage(data,method="ward", metric="euclidean")
#ward methodu datalar arasındaki varyansı(dağınıklığı) en aza indirecek şekilde çalışır
#ward tüm kümleer bitene kadar varyansı en az artıracak şekild ekümeleri birleştirir örn 1. küme ve 2. küme 
#metric iki nokta arasındaki uzaklığı nasıl ölçeceğmizi sorar biz burda öklid ile ölçtük
dendrogram(linkaged_data)
plt.show()
l_data = AgglomerativeClustering(n_clusters=2, linkage="ward")#bir parametre vermeseydik tüm guruplar birleşene kadar devam ederdi biz elinde 2 büyük gurup kalanan kadar devam et dedik
#başlangıçta her veir bir kümedir sonra birbirine en yakın olan kümeler birleşir sonra bu kümeler de birleşir
labels = l_data.fit_predict(data)
plt.scatter(x, y, c=labels)#
plt.show()
