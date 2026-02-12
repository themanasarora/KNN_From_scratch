import numpy as np
from collections import Counter

def euclidean_distance(x1,x2):
  return np.sqrt(np.sum((x1-x2)**2))

def predict_proba(self, X):
    probs = []
    for x in X:
        distances = np.linalg.norm(self.X_train - x, axis=1)
        k_indices = np.argsort(distances)[:self.k]
        k_labels = self.y_train[k_indices]

        counts = Counter(k_labels)
        total = sum(counts.values())
        probs.append({cls: cnt/total for cls, cnt in counts.items()})
    return probs


class Knn:
    def __init__(self, k=5):
        self.k=k

    def fit(self,X,y):
        self.X_train=X
        self.y_train=y

    def predict(self,X):
        predicted_labels = [self._predict(x) for x in X]
        return np.array(predicted_labels)

    def _predict(self,x):
      #compute distances
      distance = np.linalg.norm(self.X_train - x, axis=1)

      #get k nearest labels
      k_indices=np.argsort(distance)[:self.k]
      k_nearest_label=[self.y_train[i] for i in k_indices]
      #majority vote(most common class label)
      most_common=Counter(k_nearest_label).most_common(1)
      return most_common[0][0]
  
