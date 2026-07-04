import pandas as pd

#Load dataset
data = pd.read_csv("Mall_Customers.csv")

#Show first 5 rows
print(data.head())

#Dataset information
print(data.info())

#Check missing values
print(data.isnull().sum())

#select feature for clustering
X = data[['Annual Income (k$)','Spending Score (1-100)']]
print(X.head())

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11),wcss)
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

#Apply K-Means
kmeans=KMeans(n_clusters=5,random_state=42)

y_kmeans=kmeans.fit_predict(X)

print(y_kmeans)

import matplotlib.pyplot as plt

plt.scatter(X.iloc[:,0],X.iloc[:,1],c=y_kmeans,cmap='rainbow')

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments')

plt.show()