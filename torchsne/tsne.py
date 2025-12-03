import torch
import numpy as np

class TSNE:
    """t-Distributed Stochastic Neighbor Embedding (t-SNE) using PyTorch.
    
    t-SNE is a manifold learning technique for dimensionality reduction.
    It converts similarities between data points to joint probabilities and
    tries to minimize the Kullback-Leibler divergence between the joint
    probabilities of the low-dimensional embedding and the high-dimensional
    data.
    
    Parameters
    ----------
    n_components : int, default=2
        Dimension of the embedded space.
    
    perplexity : float, default=30.0
        The perplexity is related to the number of nearest neighbors that
        is used in other manifold learning algorithms. Larger datasets
        usually require a larger perplexity. Consider selecting a value
        between 5 and 50.
    
    early_exaggeration : float, default=12.0
        Controls how tight natural clusters in the original space are in
        the embedded space and how much space will be between them.
    
    learning_rate : float, default=200.0
        The learning rate for t-SNE is usually in the range [10.0, 1000.0].
        If the learning rate is too high, the data may look like a "ball" with
        any point approximately equidistant from its nearest neighbors.
        If the learning rate is too low, most points may look compressed in
        a dense cloud with few outliers.
    
    n_iter : int, default=1000
        Maximum number of iterations for the optimization.
    
    n_iter_without_progress : int, default=30
        Maximum number of iterations without progress before stopping.
    
    min_grad_norm : float, default=1e-7
        If the gradient norm is below this threshold, the optimization will
        be stopped.
    
    metric : str, default='euclidean'
        The metric to use when calculating distance between instances in a
        feature array. Currently only 'euclidean' is supported.
    
    init : str or ndarray, default='random'
        Initialization of embedding. Possible options are 'random', 'pca',
        or an ndarray of shape (n_samples, n_components).
    
    verbose : int, default=0
        Verbosity level. If verbose > 0, print progress messages.
    
    random_state : int, RandomState instance or None, default=None
        Determines the random number generator used for initialization.
    
    method : str, default='barnes_hut'
        Currently only 'exact' method is implemented.
    
    angle : float, default=0.5
        Not used in the exact method.
    
    n_jobs : int, default=None
        Not used in the PyTorch implementation.
    
    Attributes
    ----------
    embedding_ : array, shape (n_samples, n_components)
        Stores the embedding vectors.
    
    Examples
    --------
    >>> from torchsne import TSNE
    >>> import numpy as np
    >>> X = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
    >>> tsne = TSNE(n_components=2, random_state=0)
    >>> X_embedded = tsne.fit_transform(X)
    >>> X_embedded.shape
    (4, 2)
    """
    
    def __init__(self, n_components=2, perplexity=30.0, early_exaggeration=12.0, learning_rate=200.0, n_iter=1000,
                 n_iter_without_progress=30, min_grad_norm=1e-7, metric='euclidean', init='random', verbose=0,
                 random_state=None, method='barnes_hut', angle=0.5, n_jobs=None):
        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.n_iter_without_progress = n_iter_without_progress
        self.min_grad_norm = min_grad_norm
        self.metric = metric
        self.init = init
        self.verbose = verbose
        self.random_state = random_state
        self.method = method
        self.angle = angle
        self.n_jobs = n_jobs
        
        # Check if CUDA is available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def fit(self, X, y=None):
        """Fit X into an embedded space.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        
        y : ignored
            Not used, present here for API consistency by convention.
        
        Returns
        -------
        self : object
            Fitted estimator.
        """
        self.embedding_ = self._fit(X)
        return self.embedding_
    
    def fit_transform(self, X, y=None):
        """Fit X into an embedded space and return that transformed output.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        
        y : ignored
            Not used, present here for API consistency by convention.
        
        Returns
        -------
        X_new : array-like of shape (n_samples, n_components)
            Embedding of the training data in low-dimensional space.
        """
        return self._fit(X)
    
    def _fit(self, X):
        """Internal method to fit the t-SNE model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        
        Returns
        -------
        X_new : array-like of shape (n_samples, n_components)
            Embedding of the training data in low-dimensional space.
        """
        # Convert input to numpy array if it's not already
        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X)
        
        # Check input dimensions
        if X.ndim != 2:
            raise ValueError("Input must be a 2-dimensional array")
        
        n_samples, n_features = X.shape
        
        # Set random seed
        if self.random_state is not None:
            np.random.seed(self.random_state)
            torch.manual_seed(self.random_state)
        
        # Initialize embedding
        if self.init == 'random':
            embedding = np.random.randn(n_samples, self.n_components) * 1e-4
        elif self.init == 'pca':
            from sklearn.decomposition import PCA
            pca = PCA(n_components=self.n_components, random_state=self.random_state)
            embedding = pca.fit_transform(X)
        else:
            embedding = np.asarray(self.init)
            if embedding.shape != (n_samples, self.n_components):
                raise ValueError("init must be of shape (n_samples, n_components)")
        
        # Convert to torch tensor and move to device
        embedding = torch.tensor(embedding, dtype=torch.float32, device=self.device)
        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        
        # Compute pairwise distances
        distances = self._compute_pairwise_distances(X)
        
        # Optimization parameters
        n_iter_early_exaggeration = min(250, self.n_iter)
        
        # Compute joint probabilities with early exaggeration
        P = self._compute_joint_probabilities(distances, self.perplexity, self.early_exaggeration)
        
        # Optimization
        if self.verbose > 0:
            print(f"[{self.device}] Fitting t-SNE...")
        
        # Early exaggeration phase
        if self.verbose > 0:
            print("Early exaggeration phase...")
        
        for i in range(n_iter_early_exaggeration):
            # Compute gradient
            grad = self._compute_gradient(embedding, P)
            
            # Update embedding
            embedding -= self.learning_rate * grad
            
            # Normalize embedding
            embedding -= embedding.mean(dim=0)
            embedding /= embedding.std(dim=0, keepdim=True)
            
            # Compute cost
            if i % 10 == 0:
                cost = self._compute_cost(embedding, P)
                if self.verbose > 0:
                    print(f"Iteration {i}: cost = {cost:.4f}")
        
        # Normal phase (without early exaggeration)
        if self.verbose > 0:
            print("Normal optimization phase...")
        
        # Recompute P without early exaggeration
        P = self._compute_joint_probabilities(distances, self.perplexity, 1.0)
        
        for i in range(n_iter_early_exaggeration, self.n_iter):
            # Compute gradient
            grad = self._compute_gradient(embedding, P)
            
            # Update embedding
            embedding -= self.learning_rate * grad
            
            # Normalize embedding
            embedding -= embedding.mean(dim=0)
            embedding /= embedding.std(dim=0, keepdim=True)
            
            # Compute cost
            if i % 10 == 0:
                cost = self._compute_cost(embedding, P)
                if self.verbose > 0:
                    print(f"Iteration {i}: cost = {cost:.4f}")
        
        return embedding.cpu().numpy()
    
    def _compute_pairwise_distances(self, X):
        """Compute pairwise Euclidean distances between samples in X.
        
        Parameters
        ----------
        X : torch.Tensor of shape (n_samples, n_features)
            Input samples.
        
        Returns
        -------
        distances : torch.Tensor of shape (n_samples, n_samples)
            Pairwise Euclidean distances between samples.
        """
        # Compute squared Euclidean distances
        sum_X = (X ** 2).sum(dim=1, keepdim=True)
        distances = sum_X + sum_X.T - 2 * X @ X.T
        return torch.clamp(distances, min=0.0)
    
    def _compute_joint_probabilities(self, distances, perplexity, early_exaggeration):
        """Compute joint probabilities P_ij from pairwise distances.
        
        Parameters
        ----------
        distances : torch.Tensor of shape (n_samples, n_samples)
            Pairwise distances between samples.
        
        perplexity : float
            Perplexity parameter.
        
        early_exaggeration : float
            Early exaggeration parameter.
        
        Returns
        -------
        P : torch.Tensor of shape (n_samples, n_samples)
            Joint probabilities.
        """
        n_samples = distances.shape[0]
        
        # Compute conditional probabilities P(i|j)
        P = torch.zeros(n_samples, n_samples, device=self.device)
        
        for i in range(n_samples):
            # Compute conditional probabilities for row i
            P[i, :] = self._compute_conditional_probabilities(distances[i, :], perplexity)
        
        # Symmetrize and normalize
        P = (P + P.T) / (2 * n_samples)
        
        # Early exaggeration
        P *= early_exaggeration
        
        # Clamp to avoid numerical issues
        P = torch.clamp(P, min=1e-12)
        
        return P
    
    def _compute_conditional_probabilities(self, distances_i, perplexity):
        """Compute conditional probabilities P(j|i) for a single sample i.
        
        Parameters
        ----------
        distances_i : torch.Tensor of shape (n_samples,)
            Distances from sample i to all other samples.
        
        perplexity : float
            Perplexity parameter.
        
        Returns
        -------
        P_i : torch.Tensor of shape (n_samples,)
            Conditional probabilities for sample i.
        """
        # distances_i is a 1D tensor of distances from point i to all other points
        
        # Exclude the diagonal element (distance to self)
        distances_i = distances_i.clone()
        distances_i[distances_i.shape[0] // 2] = float('inf')
        
        # Compute entropy
        target_entropy = np.log2(perplexity)
        
        # Binary search for sigma
        sigma_min = 1e-10
        sigma_max = 1e2
        
        for _ in range(50):
            sigma = (sigma_min + sigma_max) / 2
            P = torch.exp(-distances_i / (2 * sigma ** 2))
            P /= P.sum()
            entropy = -torch.sum(P * torch.log2(P + 1e-12))
            
            if entropy < target_entropy:
                sigma_min = sigma
            else:
                sigma_max = sigma
        
        P = torch.exp(-distances_i / (2 * sigma ** 2))
        P /= P.sum()
        
        return P
    
    def _compute_gradient(self, Y, P):
        """Compute the gradient of the KL divergence.
        
        Parameters
        ----------
        Y : torch.Tensor of shape (n_samples, n_components)
            Current embedding.
        
        P : torch.Tensor of shape (n_samples, n_samples)
            Joint probabilities from the high-dimensional space.
        
        Returns
        -------
        grad : torch.Tensor of shape (n_samples, n_components)
            Gradient of the KL divergence with respect to Y.
        """
        n_samples = Y.shape[0]
        
        # Compute pairwise distances in the embedding space
        distances_Y = self._compute_pairwise_distances(Y)
        
        # Compute Q distribution
        Q = torch.pow(1.0 + distances_Y, -1)
        Q.fill_diagonal_(0.0)
        Q /= Q.sum()
        Q = torch.clamp(Q, min=1e-12)
        
        # Compute gradient
        PQ = P - Q
        PQ = PQ.unsqueeze(2) * 4.0
        
        Y_diff = Y.unsqueeze(1) - Y.unsqueeze(0)
        
        grad = PQ * Y_diff * torch.pow(1.0 + distances_Y, -1).unsqueeze(2)
        grad = grad.sum(dim=1)
        
        return grad
    
    def _compute_cost(self, Y, P):
        """Compute the KL divergence between P and Q.
        
        Parameters
        ----------
        Y : torch.Tensor of shape (n_samples, n_components)
            Current embedding.
        
        P : torch.Tensor of shape (n_samples, n_samples)
            Joint probabilities from the high-dimensional space.
        
        Returns
        -------
        cost : float
            KL divergence between P and Q.
        """
        # Compute pairwise distances in the embedding space
        distances_Y = self._compute_pairwise_distances(Y)
        
        # Compute Q distribution
        Q = torch.pow(1.0 + distances_Y, -1)
        Q.fill_diagonal_(0.0)
        Q /= Q.sum()
        Q = torch.clamp(Q, min=1e-12)
        
        # Compute KL divergence
        cost = torch.sum(P * torch.log(P / Q))
        
        return cost.item()