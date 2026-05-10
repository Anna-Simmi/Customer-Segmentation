# ==========================================
# Customer Segmentation using K-Means
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
import joblib

# ==========================================
# Load Dataset
# ==========================================
dataset = pd.read_csv("Mall_Customers.csv")

# Display First 5 Rows
print("\n===== First 5 Rows of Dataset =====")
print(dataset.head())

# ==========================================
# Select Features
# ==========================================
X = dataset[['Annual Income (k$)', 'Spending Score (1-100)']]

# ==========================================
# Feature Scaling
# ==========================================
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Save Scaler
joblib.dump(scaler, "scaler.pkl")

print("\nScaler saved successfully!")

# ==========================================
# Elbow Method
# ==========================================
wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

# ==========================================
# Plot Elbow Method Graph
# ==========================================
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title('Elbow Method')

plt.xlabel('Number of Clusters')

plt.ylabel('WCSS')

plt.grid(True)

# Save Graph
plt.savefig("elbow_method.png")

plt.close()

print("\nElbow graph saved as elbow_method.png")

# ==========================================
# Apply K-Means Clustering
# ==========================================
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42,
    n_init=10
)

y_kmeans = kmeans.fit_predict(X_scaled)

# Save Model
joblib.dump(kmeans, "kmeans_model.pkl")

print("KMeans model saved successfully!")

# ==========================================
# Add Cluster Labels
# ==========================================
dataset['Cluster'] = y_kmeans

# Display Clustered Dataset
print("\n===== Clustered Dataset =====")

print(dataset.head())

# ==========================================
# Model Evaluation
# ==========================================
silhouette = silhouette_score(X_scaled, y_kmeans)

db_index = davies_bouldin_score(X_scaled, y_kmeans)

print("\n===== Model Evaluation =====")

print(f"Silhouette Score        : {silhouette:.2f}")

print(f"Davies-Bouldin Score    : {db_index:.2f}")

print(f"WCSS (Inertia)          : {kmeans.inertia_:.2f}")

# ==========================================
# Visualize Clusters
# ==========================================
plt.figure(figsize=(10, 6))

colors = ['red', 'blue', 'green', 'cyan', 'magenta']

for cluster in range(5):

    plt.scatter(
        X.iloc[y_kmeans == cluster, 0],
        X.iloc[y_kmeans == cluster, 1],
        s=100,
        c=colors[cluster],
        label=f'Cluster {cluster}'
    )

# ==========================================
# Plot Centroids
# ==========================================
centroids = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=300,
    c='yellow',
    marker='X',
    edgecolors='black',
    label='Centroids'
)

# ==========================================
# Graph Labels
# ==========================================
plt.title('Customer Segmentation using K-Means')

plt.xlabel('Annual Income (k$)')

plt.ylabel('Spending Score (1-100)')

plt.legend()

plt.grid(True)

# Save Cluster Graph
plt.savefig("customer_clusters.png")

plt.close()

print("\nCluster graph saved as customer_clusters.png")

# ==========================================
# Predict New Customer Cluster
# ==========================================
print("\n===== Predict New Customer Cluster =====")

income = float(input("Enter Annual Income (k$): "))

spending = float(input("Enter Spending Score (1-100): "))

# Create DataFrame
new_customer = pd.DataFrame({
    'Annual Income (k$)': [income],
    'Spending Score (1-100)': [spending]
})

# Scale Input
new_customer_scaled = scaler.transform(new_customer)

# Predict Cluster
predicted_cluster = kmeans.predict(new_customer_scaled)

cluster = predicted_cluster[0]

# ==========================================
# Cluster Labels
# ==========================================
cluster_labels = {
    0: "Standard Customers",
    1: "High Income - High Spending",
    2: "Low Income - Low Spending",
    3: "High Income - Low Spending",
    4: "Low Income - High Spending"
}

# ==========================================
# Final Output
# ==========================================
print(f"\nCustomer belongs to Cluster : {cluster}")

print(f"Customer Type               : {cluster_labels[cluster]}")

print("\nProgram executed successfully!")