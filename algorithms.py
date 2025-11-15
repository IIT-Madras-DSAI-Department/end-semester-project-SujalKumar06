import numpy as np
import random
from collections import Counter
from scipy import stats

# ------------------------------------------------------------------
# 1. Metrics and Data Helpers
# ------------------------------------------------------------------

def weighted_f1_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    classes = np.unique(y_true)
    
    total_weighted_f1 = 0.0
    total_support = len(y_true)

    if total_support == 0:
        return 0.0

    for k in classes:
        TP = np.sum((y_true == k) & (y_pred == k))
        FP = np.sum((y_true != k) & (y_pred == k))
        FN = np.sum((y_true == k) & (y_pred != k))
        
        support = np.sum(y_true == k)
        
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        total_weighted_f1 += f1 * support

    return total_weighted_f1 / total_support

def load_data_from_csv(file_path):
    print(f"Loading data from {file_path}...")
    try:
        data = np.loadtxt(file_path, delimiter=',', skiprows=1)
    except Exception as e:
        print(f"Error loading {file_path}. Check file format.")
        print(f"Details: {e}")
        return None, None
        
    y = data[:, 0].astype(np.uint8)
    X = data[:, 1:].astype(np.uint8)
    
    print(f"Loaded {X.shape[0]} samples.")
    return X, y

def scale_data(X_train, X_val):
    print("Scaling data...")
    X_train_float = X_train.astype(np.float64)
    X_val_float = X_val.astype(np.float64)
    
    mean = np.mean(X_train_float, axis=0)
    std = np.std(X_train_float, axis=0)
    std[std == 0] = 1e-8
    
    X_train_scaled = (X_train_float - mean) / std
    X_val_scaled = (X_val_float - mean) / std
    return X_train_scaled, X_val_scaled

def add_bias(x):
    try:
        m, n = x.shape
    except:
        x = x[:, np.newaxis]
        m, n = x.shape
    
    x_b = np.c_[np.ones((m, 1)), x]
    return x_b, m, n

def add_bias_for_perceptron(X):
    return np.hstack((np.ones((X.shape[0], 1)), X))

# ------------------------------------------------------------------
# 2. Logistic & Linear Regression (Mini-Batch)
# ------------------------------------------------------------------

def compute_loss(y, y_hat):
    m = y.shape[0]
    loss = - (y * np.log(y_hat + 1e-15) + (1 - y) * np.log(1 - y_hat + 1e-15))
    return float(np.mean(loss))

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def predict(x, theta, threshold = 0.5):
    m = len(x)
    x_b = np.c_[np.ones((m, 1)), x]
    linear = np.dot(x_b, theta)
    probabilities = sigmoid(linear)
    ypred = (probabilities >= threshold).astype(int)
    return (probabilities, ypred)

def logistic_regression(x, y, mini_batch_size=100, learning_rate=0.01, n_epochs = 10):
    x_b, m, n = add_bias(x)
    y = y.reshape(-1,1)
    theta = np.random.randn(n + 1, 1)
    logloss = []

    n_batches = m // mini_batch_size
    if m % mini_batch_size != 0:
        n_batches += 1
    
    for epoch in range(n_epochs):
        indices = np.random.permutation(m)
        x_shuffled = x_b[indices]
        y_shuffled = y[indices]

        for i in range(n_batches):
            start_idx = i * mini_batch_size
            end_idx = min(start_idx + mini_batch_size, m)
            x_batch = x_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx].reshape(-1,1)
            
            if x_batch.shape[0] == 0:
                continue

            linear = np.dot(x_batch, theta)
            predictions = sigmoid(linear)
            errors = (predictions - y_batch)
            gradients = (1.0/x_batch.shape[0]) * np.dot(x_batch.T, errors) 
            theta -= learning_rate * gradients
        
        linear = np.dot(x_b, theta)
        predictions = sigmoid(linear)
        loss = compute_loss(y, predictions)
        logloss.append(loss)
    
    return (theta, logloss)

class MultiClassLogisticRegressionOvA:
    def __init__(self, n_classes, mini_batch_size=100, learning_rate=0.01, n_epochs=10):
        self.n_classes = n_classes
        self.mini_batch_size = mini_batch_size
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.classifiers = []

    def fit(self, X_train, y_train):
        self.classifiers = []
        print(f"--- Training Logistic Regression (OvA) ---")
        for i in range(self.n_classes):
            print(f"  Training classifier for class {i} (vs. all)...")
            y_binary = (y_train == i).astype(int)
            theta, _ = logistic_regression(
                X_train, y_binary,
                mini_batch_size=self.mini_batch_size,
                learning_rate=self.lr,
                n_epochs=self.n_epochs
            )
            self.classifiers.append(theta)
        print("--- OvA Training Complete ---")

    def predict(self, X_val):
        m = X_val.shape[0]
        probas = np.zeros((m, self.n_classes))
        for i, theta in enumerate(self.classifiers):
            p_i, _ = predict(X_val, theta)
            probas[:, i] = p_i.flatten()
        return np.argmax(probas, axis=1)

class MultiClassLogisticRegressionOvO:
    def __init__(self, n_classes, mini_batch_size=100, learning_rate=0.01, n_epochs=10):
        self.n_classes = n_classes
        self.mini_batch_size = mini_batch_size
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.classifiers = {}

    def fit(self, X_train, y_train):
        self.classifiers = {}
        num_classifiers = self.n_classes * (self.n_classes - 1) // 2
        print(f"--- Training Logistic Regression (OvO) with {num_classifiers} classifiers ---")
        count = 0
        for i in range(self.n_classes):
            for j in range(i + 1, self.n_classes):
                count += 1
                print(f"  Training classifier {count}/{num_classifiers} ({i} vs. {j})...")
                indices = (y_train == i) | (y_train == j)
                X_pair = X_train[indices]
                y_pair_orig = y_train[indices]
                y_binary = (y_pair_orig == i).astype(int)
                theta, _ = logistic_regression(
                    X_pair, y_binary,
                    mini_batch_size=self.mini_batch_size,
                    learning_rate=self.lr,
                    n_epochs=self.n_epochs
                )
                self.classifiers[(i, j)] = theta

    def predict(self, X_val):
        votes = np.zeros((X_val.shape[0], self.n_classes))
        for (i, j), theta in self.classifiers.items():
            _, ypred = predict(X_val, theta)
            ypred = ypred.flatten()
            votes[ypred == 1, i] += 1
            votes[ypred == 0, j] += 1
        return np.argmax(votes, axis=1)

class LinearRegression:
    def __init__(self, learning_rate=0.01, n_epochs=100, mini_batch_size=100):
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = mini_batch_size
        self.theta = None

    def fit(self, X, y):
        print(f"--- Training Linear Regression ---")
        X_b, m, n = add_bias(X) 
        y = y.reshape(-1, 1)
        self.theta = np.random.randn(n + 1, 1)
        
        n_batches = m // self.batch_size
        if m % self.batch_size != 0:
            n_batches += 1
            
        for epoch in range(self.n_epochs):
            indices = np.random.permutation(m)
            X_shuffled = X_b[indices]
            y_shuffled = y[indices]
            
            for i in range(n_batches):
                start_idx = i * self.batch_size
                end_idx = min(start_idx + self.batch_size, m)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]

                if X_batch.shape[0] == 0:
                    continue
                
                y_hat = np.dot(X_batch, self.theta)
                errors = y_hat - y_batch
                gradients = (1.0 / X_batch.shape[0]) * np.dot(X_batch.T, errors)
                self.theta -= self.lr * gradients
            
            if (epoch + 1) % 10 == 0:
                y_hat_full = np.dot(X_b, self.theta)
                mse = np.mean((y_hat_full - y)**2)
                print(f"  Epoch {epoch+1}/{self.n_epochs}, MSE: {mse:.4f}")
        
        print("--- Linear Regression Training Complete ---")

    def predict(self, X):
        if self.theta is None:
            raise ValueError("Model not trained yet. Call .fit() first.")
            
        m = X.shape[0]
        X_b = np.c_[np.ones((m, 1)), X]
        return np.dot(X_b, self.theta)

# ------------------------------------------------------------------
# 3. Perceptron
# ------------------------------------------------------------------

class BinaryPerceptron:
    def __init__(self, learning_rate=0.01, n_epochs=10):
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.weights = None
        
    def fit(self, X_biased, y):
        n_samples, n_features = X_biased.shape
        self.weights = np.zeros(n_features)
        y_ = np.where(y <= 0, -1, 1)
        for _ in range(self.n_epochs):
            for i in range(n_samples):
                X_i = X_biased[i]
                y_i = y_[i]
                linear_output = np.dot(X_i, self.weights)
                y_pred = np.where(linear_output >= 0.0, 1, -1)
                if y_i != y_pred:
                    self.weights += self.lr * y_i * X_i
                    
    def score(self, X_biased):
        return np.dot(X_biased, self.weights)
        
    def predict(self, X_biased):
        return np.where(self.score(X_biased) >= 0.0, 1, -1)

class PerceptronOvA:
    def __init__(self, n_classes, learning_rate=0.01, n_epochs=10):
        self.n_classes = n_classes
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.classifiers = []

    def fit(self, X_biased, y):
        self.classifiers = []
        print(f"--- Training Perceptron (OvA) ---")
        for i in range(self.n_classes):
            print(f"  Training classifier for class {i} (vs. all)...")
            y_binary = np.where(y == i, 1, -1)
            clf = BinaryPerceptron(learning_rate=self.lr, n_epochs=self.n_epochs)
            clf.fit(X_biased, y_binary)
            self.classifiers.append(clf)
            
    def predict(self, X_biased):
        scores = np.zeros((X_biased.shape[0], self.n_classes))
        for i, clf in enumerate(self.classifiers):
            scores[:, i] = clf.score(X_biased)
        return np.argmax(scores, axis=1)

class PerceptronOvO:
    def __init__(self, n_classes, learning_rate=0.01, n_epochs=10):
        self.n_classes = n_classes
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.classifiers = {} 

    def fit(self, X_biased, y):
        self.classifiers = {}
        num_classifiers = self.n_classes * (self.n_classes - 1) // 2
        print(f"--- Training Perceptron (OvO) with {num_classifiers} classifiers ---")
        count = 0
        for i in range(self.n_classes):
            for j in range(i + 1, self.n_classes):
                count += 1
                print(f"  Training classifier {count}/{num_classifiers} ({i} vs. {j})...")
                indices = (y == i) | (y == j)
                X_pair = X_biased[indices]
                y_pair_orig = y[indices]
                y_binary = np.where(y_pair_orig == i, 1, -1)
                clf = BinaryPerceptron(learning_rate=self.lr, n_epochs=self.n_epochs)
                clf.fit(X_pair, y_binary)
                self.classifiers[(i, j)] = clf

    def predict(self, X_biased):
        votes = np.zeros((X_biased.shape[0], self.n_classes))
        for (i, j), clf in self.classifiers.items():
            preds_binary = clf.predict(X_biased)
            votes[preds_binary == 1, i] += 1
            votes[preds_binary == -1, j] += 1
        return np.argmax(votes, axis=1)

# ------------------------------------------------------------------
# 4. Linear SVM
# ------------------------------------------------------------------

class BinaryLinearSVM:
    def __init__(self, learning_rate=0.01, n_epochs=20, reg_strength=0.01):
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.reg = reg_strength
        self.weights = None
        
    def fit(self, X_biased, y):
        n_samples, n_features = X_biased.shape
        self.weights = np.zeros(n_features)
        y_ = np.where(y <= 0, -1, 1)

        for _ in range(self.n_epochs):
            for i in range(n_samples):
                idx = np.random.randint(0, n_samples)
                X_i = X_biased[idx]
                y_i = y_[idx]
                condition = y_i * np.dot(X_i, self.weights)
                
                if condition < 1:
                    grad = -y_i * X_i + 2 * self.reg * self.weights
                else:
                    grad = 2 * self.reg * self.weights
                self.weights -= self.lr * grad
                    
    def score(self, X_biased):
        return np.dot(X_biased, self.weights)
        
    def predict(self, X_biased):
        return np.where(self.score(X_biased) >= 0.0, 1, -1)

class SvmOvA:
    def __init__(self, n_classes, learning_rate=0.01, n_epochs=20, reg_strength=0.01):
        self.n_classes = n_classes
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.reg = reg_strength
        self.classifiers = []

    def fit(self, X_biased, y):
        self.classifiers = []
        print(f"--- Training Linear SVM (OvA) ---")
        for i in range(self.n_classes):
            print(f"  Training classifier for class {i} (vs. all)...")
            y_binary = np.where(y == i, 1, -1)
            clf = BinaryLinearSVM(
                learning_rate=self.lr, 
                n_epochs=self.n_epochs, 
                reg_strength=self.reg
            )
            clf.fit(X_biased, y_binary)
            self.classifiers.append(clf)
            
    def predict(self, X_biased):
        scores = np.zeros((X_biased.shape[0], self.n_classes))
        for i, clf in enumerate(self.classifiers):
            scores[:, i] = clf.score(X_biased)
        return np.argmax(scores, axis=1)

class SvmOvO:
    def __init__(self, n_classes, learning_rate=0.01, n_epochs=10, reg_strength=0.01):
        self.n_classes = n_classes
        self.lr = learning_rate
        self.n_epochs = n_epochs
        self.reg = reg_strength
        self.classifiers = {} 

    def fit(self, X_biased, y):
        self.classifiers = {}
        num_classifiers = self.n_classes * (self.n_classes - 1) // 2
        print(f"--- Training Linear SVM (OvO) with {num_classifiers} classifiers ---")
        count = 0
        for i in range(self.n_classes):
            for j in range(i + 1, self.n_classes):
                count += 1
                print(f"  Training classifier {count}/{num_classifiers} ({i} vs. {j})...")
                indices = (y == i) | (y == j)
                X_pair = X_biased[indices]
                y_pair_orig = y[indices]
                y_binary = np.where(y_pair_orig == i, 1, -1)
                clf = BinaryLinearSVM(
                    learning_rate=self.lr, 
                    n_epochs=self.n_epochs, 
                    reg_strength=self.reg
                )
                clf.fit(X_pair, y_binary)
                self.classifiers[(i, j)] = clf

    def predict(self, X_biased):
        votes = np.zeros((X_biased.shape[0], self.n_classes))
        for (i, j), clf in self.classifiers.items():
            preds_binary = clf.predict(X_biased)
            votes[preds_binary == 1, i] += 1
            votes[preds_binary == -1, j] += 1
        return np.argmax(votes, axis=1)

# ------------------------------------------------------------------
# 5. Decision Tree & Random Forest
# ------------------------------------------------------------------

class DecisionTreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None
    
class DecisionTreeClassifier:
    def __init__(self, max_depth=10, min_samples_split=2, feature_indices = None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.feature_indices = feature_indices

    def fit(self, X, y):
        if not self.feature_indices:
            self.feature_indices = list(np.arange(X.shape[1]))
        self.root = self._build_tree(X, y)

    def _build_tree(self, X, y, depth=0):
        num_samples = len(y)
        
        if (depth >= self.max_depth or
            len(set(y)) == 1 or
            num_samples < self.min_samples_split):
            
            leaf_value = self._most_common_label(y)
            return DecisionTreeNode(value=leaf_value)
            
        best_feat, best_thresh = self._best_split(X, y)
        
        if best_feat is None:
            leaf_value = self._most_common_label(y)
            return DecisionTreeNode(value=leaf_value)

        left_idx = X[:, best_feat] <= best_thresh
        right_idx = X[:, best_feat] > best_thresh
        
        if np.sum(left_idx) == 0 or np.sum(right_idx) == 0:
            leaf_value = self._most_common_label(y)
            return DecisionTreeNode(value=leaf_value)
            
        left = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right = self._build_tree(X[right_idx], y[right_idx], depth + 1)
        return DecisionTreeNode(feature_index=best_feat, threshold=best_thresh, left=left, right=right)

    def _best_split(self, X, y):
        best_gain = 0
        split_idx, split_thresh = None, None

        for feat_idx in self.feature_indices:
            thresholds = np.unique(X[:, feat_idx])
            
            if len(thresholds) > 10:
                thresholds = np.random.choice(thresholds, 10, replace=False)

            for thresh in thresholds:
                gain = self._gini_gain(y, X[:, feat_idx], thresh)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = thresh
                    
        return split_idx, split_thresh

    def _gini_gain(self, y, feature_column, threshold):
        parent_gini = self._gini(y)
        left_idx = feature_column <= threshold
        right_idx = feature_column > threshold

        if len(y[left_idx]) == 0 or len(y[right_idx]) == 0:
            return 0

        n = len(y)
        n_left, n_right = len(y[left_idx]), len(y[right_idx])
        gini_left = self._gini(y[left_idx])
        gini_right = self._gini(y[right_idx])
        child_gini = (n_left / n) * gini_left + (n_right / n) * gini_right

        return parent_gini - child_gini

    def _gini(self, y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities**2)

    def _most_common_label(self, y):
        if len(y) == 0:
            return None
        counter = Counter(y)
        most_common = counter.most_common(1)[0][0]
        return most_common

    def predict(self, X):
        return np.array([self._predict(inputs, self.root) for inputs in X])

    def _predict(self, inputs, node):
        if node.is_leaf_node():
            return node.value
            
        if inputs[node.feature_index] <= node.threshold:
            return self._predict(inputs, node.left)
        else:
            return self._predict(inputs, node.right)

class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, max_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_features = X.shape[1]
        
        if self.max_features is None:
            self.max_features = int(np.sqrt(n_features))
        elif self.max_features > n_features:
            self.max_features = n_features
            
        print(f"--- Training Random Forest ---")
        print(f"  Num trees: {self.n_trees}")
        print(f"  Max depth: {self.max_depth}")
        print(f"  Features per tree: {self.max_features} (out of {n_features})")

        for tci in range(self.n_trees):
            print(f"  Building tree {tci+1}/{self.n_trees}...")
            
            X_sample, y_sample = self._bootstrap_sample(X, y)
            feature_indices = random.sample(range(n_features), self.max_features)
            
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                feature_indices = feature_indices
            )
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
            
        print("--- Random Forest Training Complete ---")

    def _bootstrap_sample(self, X, y):
        n_samples = len(X)
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]

    def predict(self, X):
        print("\n--- Predicting with Random Forest ---")
        tree_preds = [tree.predict(X) for tree in self.trees]
        tree_preds_transposed = np.swapaxes(tree_preds, 0, 1)
        return np.array([self._most_common_label(preds) for preds in tree_preds_transposed])

    def _most_common_label(self, labels):
        return Counter(labels).most_common(1)[0][0]

# ------------------------------------------------------------------
# 6. K-Nearest Neighbors (KNN)
# ------------------------------------------------------------------

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2)**2))

def knn_predict(X_val_scaled, X_train_scaled, y_train, k):
    print(f"Running KNN for {X_val_scaled.shape[0]} validation samples... (This will be slow!)")
    y_pred = []
    
    for i, x_val in enumerate(X_val_scaled):
        if (i+1) % 50 == 0:
            print(f"  ...processed {i+1}/{X_val_scaled.shape[0]} samples")
            
        distances = [euclidean_distance(x_val, x_train) for x_train in X_train_scaled]
        k_indices = np.argsort(distances)[:k]
        k_nearest_labels = [y_train[i] for i in k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)
        y_pred.append(most_common[0][0])
        
    return np.array(y_pred)

# ------------------------------------------------------------------
# 7. K-Means Clustering
# ------------------------------------------------------------------

class KMeans:
    def __init__(self, k=10, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.clusters = None

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2)**2))

    def fit(self, X):
        print(f"--- Training K-Means with k={self.k} ---")
        n_samples, n_features = X.shape
        
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_indices]
        
        for i in range(self.max_iters):
            self.clusters = np.zeros(n_samples, dtype=int)
            
            for j, sample in enumerate(X):
                distances = [self._euclidean_distance(sample, centroid) for centroid in self.centroids]
                self.clusters[j] = np.argmin(distances)

            new_centroids = np.zeros((self.k, n_features))
            for cluster_idx in range(self.k):
                cluster_samples = X[self.clusters == cluster_idx]
                
                if len(cluster_samples) > 0:
                    new_centroids[cluster_idx] = np.mean(cluster_samples, axis=0)
                else:
                    new_centroids[cluster_idx] = X[np.random.choice(n_samples)]

            centroid_shift = np.sum([self._euclidean_distance(new_centroids[c], self.centroids[c]) for c in range(self.k)])
            self.centroids = new_centroids
            
            if (i+1) % 10 == 0:
                print(f"  Iteration {i+1}/{self.max_iters}, Centroid shift: {centroid_shift:.4f}")
                
            if centroid_shift < self.tol:
                print(f"  Convergence reached at iteration {i+1}.")
                break
                
        print("--- K-Means Training Complete ---")

    def predict(self, X):
        if self.centroids is None:
            raise ValueError("Model not trained yet. Call .fit() first.")
            
        predictions = np.zeros(X.shape[0], dtype=int)
        for j, sample in enumerate(X):
            distances = [self._euclidean_distance(sample, centroid) for centroid in self.centroids]
            predictions[j] = np.argmin(distances)
            
        return predictions
    
# ------------------------------------------------------------------
# 7. XGBoostMulticlassClassifier
# ------------------------------------------------------------------
    
class Node:
    def __init__(self, is_leaf=False, leaf_value=None, split_feature=None, split_threshold=None, left_child=None, right_child=None, default_direction=None):
        self.is_leaf = is_leaf
        self.leaf_value = leaf_value
        self.split_feature = split_feature
        self.split_threshold = split_threshold
        self.left_child = left_child
        self.right_child = right_child
        self.default_direction = default_direction

class XGBDT:
    def __init__(self, max_depth = 3, lambda_reg = 1.0, gamma_reg = 0.0):
        self.max_depth = max_depth
        self.lambda_reg = lambda_reg
        self.gamma_reg = gamma_reg
        self.root = None
        self.X_data = None
        self.g_data = None
        self.h_data = None
        self.split_candidates = []

    def optimal_weight(self, g, h):
        G = np.sum(g)
        H = np.sum(h)
        return -G/(H + self.lambda_reg)

    def gain(self, G_parent, H_parent, G_L, H_L, G_R, H_R):
        score_L = (G_L**2) / (H_L + self.lambda_reg)
        score_R = (G_R**2) / (H_R + self.lambda_reg)
        score_Parent = (G_parent**2) / (H_parent + self.lambda_reg)
        return (score_L + score_R - score_Parent)

    def best_split(self, X_indices):
        features = self.X_data.shape[1]
        best_gain = float('-inf')
        best_feature = None
        best_threshold = None
        best_default_direction = None
        g_node = self.g_data[X_indices]
        h_node = self.h_data[X_indices]
        G_parent = np.sum(g_node)
        H_parent = np.sum(h_node)

        for idx in range(features):
            candidates = self.split_candidates[idx]
            if len(candidates) == 0:
                continue
            
            X_k_node = self.X_data[X_indices, idx]
            zero_mask = X_k_node == 0
            g_zero = np.sum(g_node[zero_mask])
            h_zero = np.sum(h_node[zero_mask])
            g_k = g_node[~zero_mask]
            h_k = h_node[~zero_mask]
            X_k = X_k_node[~zero_mask]

            if len(X_k) == 0:
                continue

            bucket_indices = np.digitize(X_k, candidates)
            G_buckets = np.bincount(bucket_indices, weights=g_k, minlength=len(candidates) + 1)
            H_buckets = np.bincount(bucket_indices, weights=h_k, minlength=len(candidates) + 1)
            G_L_agg = np.cumsum(G_buckets)
            H_L_agg = np.cumsum(H_buckets)

            for i in range(len(candidates)):
                G_L = G_L_agg[i]
                H_L = H_L_agg[i]
                G_R = G_parent - G_L
                H_R = H_parent - H_L
                gain = self.gain(G_parent, H_parent, G_L, H_L, G_R, H_R)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = idx
                    best_threshold = candidates[i]
                    best_default_direction = 'right'

            for i in range(len(candidates)):
                G_L = G_L_agg[i] + g_zero
                H_L = H_L_agg[i] + h_zero
                G_R = G_parent - G_L
                H_R = H_parent - H_L
                gain = self.gain(G_parent, H_parent, G_L, H_L, G_R, H_R)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = idx
                    best_threshold = candidates[i]
                    best_default_direction = 'left'
        return best_gain, best_feature, best_threshold, best_default_direction

    def build_tree(self, X_indices, depth):
        g_node = self.g_data[X_indices]
        h_node = self.h_data[X_indices]
        leaf_value = self.optimal_weight(g_node, h_node)

        if depth == self.max_depth or len(X_indices) == 0:
            return Node(is_leaf=True, leaf_value=leaf_value)

        gain_optimal, best_feature, best_threshold, best_default_direction = self.best_split(X_indices)

        if gain_optimal <= self.gamma_reg:
            return Node(is_leaf=True, leaf_value=leaf_value)

        X_k_node = self.X_data[X_indices, best_feature]
        if best_default_direction == 'left':
            left_mask = (X_k_node <= best_threshold)
        else:
            left_mask = (X_k_node <= best_threshold) & (X_k_node != 0)

        right_mask = ~left_mask
        left_indices = X_indices[left_mask]
        right_indices = X_indices[right_mask]
        left_child = self.build_tree(left_indices, depth + 1)
        right_child = self.build_tree(right_indices, depth + 1)

        return Node(
            is_leaf = False,
            split_feature = best_feature,
            split_threshold = best_threshold,
            left_child = left_child,
            right_child = right_child,
            default_direction = best_default_direction
        )

    def fit(self, X, g, h, split_candidates): 
        self.X_data = X
        self.g_data = g
        self.h_data = h

        self.split_candidates = split_candidates

        all_indices = np.arange(X.shape[0])
        self.root = self.build_tree(all_indices, depth=0)

    def traverse_tree(self, x, node):
        if node.is_leaf:
            return node.leaf_value
        if x[node.split_feature] == 0:
            if node.default_direction == 'left':
                return self.traverse_tree(x, node.left_child)
            else:
                return self.traverse_tree(x, node.right_child)
        if x[node.split_feature] <= node.split_threshold:
            return self.traverse_tree(x, node.left_child)
        else:
            return self.traverse_tree(x, node.right_child)

    def predict(self, X):
        return np.array([self.traverse_tree(x, self.root) for x in X])

class XGBoostMulticlassClassifier:
    def __init__(self, n_estimators=10, learning_rate=0.1, max_depth=3, lambda_reg=1.0, gamma_reg=0.0, n_buckets=32):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.lambda_reg = lambda_reg
        self.gamma_reg = gamma_reg
        self.n_buckets = n_buckets
        
        self.trees = [] 
        
        self.init_pred = None
        self.n_classes = 0
        self.split_candidates = []

    def softmax(self, x):
        e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e_x / np.sum(e_x, axis=1, keepdims=True)

    def generate_split_candidates(self, X):
        print(f"Generating {self.n_buckets} split candidates for {X.shape[1]} features...")
        n_features = X.shape[1]
        self.split_candidates = []

        for feat_idx in range(n_features):
            X_k = X[X[:, feat_idx] != 0, feat_idx]
            
            if len(X_k) == 0:
                self.split_candidates.append(np.array([]))
                continue

            percentiles = np.linspace(0, 100, self.n_buckets + 1)[1:-1]
            candidates = np.percentile(X_k, percentiles)
            
            self.split_candidates.append(np.unique(candidates))
        print("Candidate generation complete.")

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.n_classes = len(np.unique(y))
        self.trees = [[] for _ in range(self.n_classes)]

        self.generate_split_candidates(X)
        
        eps = 1e-15
        class_counts = np.bincount(y, minlength=self.n_classes)
        class_probs = np.clip(class_counts / len(y), eps, 1 - eps)
        self.init_pred = np.log(class_probs)
        
        pred = np.full((X.shape[0], self.n_classes), self.init_pred, dtype=float)
        n_samples = X.shape[0]
        sample_indices = np.arange(n_samples)

        for i in range(self.n_estimators):
            print(f"Building estimator {i + 1}/{self.n_estimators}...")
            prob = self.softmax(pred)
            g = prob.copy()
            g[sample_indices, y] -= 1
            h = prob * (1 - prob)

            for k in range(self.n_classes):
                g_k = g[:, k]
                h_k = h[:, k]

                tree = XGBDT(
                    max_depth=self.max_depth,
                    lambda_reg=self.lambda_reg,
                    gamma_reg=self.gamma_reg
                )

                tree.fit(X, g_k, h_k, self.split_candidates) 
                
                updated_k = tree.predict(X)
                pred[:, k] += self.learning_rate * updated_k
                self.trees[k].append(tree)

    def predict_proba(self, X):
        X = np.asarray(X)
        pred = np.tile(self.init_pred, (X.shape[0], 1))

        for k in range(self.n_classes):
            for tree in self.trees[k]:
                pred[:, k] += self.learning_rate * tree.predict(X)
        
        return self.softmax(pred)

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)