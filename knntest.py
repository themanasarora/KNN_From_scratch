import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn import datasets
import numpy as np
from sklearn.model_selection import train_test_split
cmap = ListedColormap(['#FF0000','#00FF00','#0000FF'])

iris = datasets.load_iris()
X,y=iris.data,iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1234)
from knn import Knn
clf = Knn(k=3)
clf.fit(X_train,y_train)
predictions=clf.predict(X_test)

accuracy=np.sum(predictions==y_test)/len(y_test)
print(accuracy)

# Text-based bar graph using numpy
bar_length = 50
acc_bar = int(accuracy * bar_length)
bar = np.array(['#'] * acc_bar + ['-'] * (bar_length - acc_bar))
print('Model Accuracy:')
print('[' + ''.join(bar) + f'] {accuracy*100:.2f}%')