!pip install gensim scikit-learn matplotlib

import gensim.downloader as api, matplotlib.pyplot as plt
from sklearn.decomposition import PCA

m=api.load("glove-wiki-gigaword-100")
w=["computer","software","internet","network","database","algorithm","keyboard","mouse","program","technology"]
p=PCA(2).fit_transform([m[i] for i in w])

for i,j in enumerate(w): plt.scatter(p[i,0],p[i,1]); plt.text(p[i,0],p[i,1],j)
plt.show()

print(m.most_similar("computer", topn=5))
