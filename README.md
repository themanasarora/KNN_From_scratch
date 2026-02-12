# K-Nearest Neighbors (KNN) Algorithm — From Scratch (NumPy Only)

This repository presents a custom implementation of the K-Nearest Neighbors (KNN) algorithm developed completely from scratch using only NumPy. No machine learning libraries such as scikit-learn were used.

The model achieves an accuracy of approximately 90%, validating the correctness and efficiency of the implementation.

---

## Highlights

• Pure NumPy implementation  
• No external ML frameworks  
• Customizable value of K  
• Euclidean distance–based classification  
• Accuracy ≈ 90%  

---

## About KNN

K-Nearest Neighbors is a non-parametric, instance-based learning algorithm.  
Instead of learning parameters, it makes predictions by comparing a test sample with the closest K samples from the training data.

Steps followed:
1. Compute distances between test point and training points  
2. Select K nearest neighbors  
3. Assign the most frequent class among neighbors  

Distance Metric Used:
• Euclidean Distance

---

## Tech Stack

• Python  
• NumPy  

## Model Performance

• Accuracy: ~90%  
• Evaluation Metric: Accuracy Score  

Performance may vary based on dataset and choice of K.

---

## How to Execute

1. Clone the repository
2. Install dependencies
3. Run the project
---

## Learning Outcomes

• Deep understanding of distance-based algorithms  
• Manual implementation of Euclidean distance  
• Insight into bias–variance tradeoff via K  
• Stronger command over NumPy operations  

---

## Possible Enhancements

• Add multiple distance metrics  
• Extend to KNN regression  
• Optimize using vectorized operations  
• Automatic K selection using cross-validation  

---
