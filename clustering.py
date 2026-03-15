from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

def apply_kmeans(features, n_clusters=2):
    model = KMeans(n_clusters=n_clusters, random_state=42)
    return model.fit_predict(features)

def apply_dbscan(features):
    model = DBSCAN(eps=0.5, min_samples=5)
    return model.fit_predict(features)

def apply_agglomerative(features, n_clusters=2):
    model = AgglomerativeClustering(n_clusters=n_clusters)
    return model.fit_predict(features)