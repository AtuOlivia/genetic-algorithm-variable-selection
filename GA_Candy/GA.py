import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict, KFold
from joblib import Parallel, delayed

class GeneticSelector:
    """
    Internal class implementing the Genetic Algorithm for variable selection.
    """
    def __init__(self, X, y, model_class, n_gen, pop_size, mutation_rate, 
                 crossover_rate, cv_folds, penalty, n_jobs, verbose):
        self.X = X
        self.y = y
        self.n_samples, self.n_features = X.shape
        self.model_class = model_class
        self.n_gen = n_gen
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.cv_folds = cv_folds
        self.penalty = penalty
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        # Calculate Total Sum of Squares (SST) once, as it's constant
        self.sst = np.sum((y - np.mean(y)) ** 2)

    def init_population(self):
        """Initialize population with random binary vectors (approx 50% selection)."""
        return np.random.choice([0, 1], size=(self.pop_size, self.n_features))

    def evaluate_fitness(self, population):
        """
        Calculate fitness for the entire population in parallel.
        Fitness = 1 - (SSE / SST) - penalty * (fraction_selected)
        """
        def _eval_ind(ind):
            # 1. Identify selected features
            cols = np.where(ind == 1)[0]
            
            # 2. Handle edge case: no features selected
            if len(cols) == 0:
                return -np.inf

            # 3. Cross-Validation
            # We predict y for every sample using a model trained on other folds
            model = self.model_class()
            cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
            
            try:
                X_subset = self.X[:, cols]
                y_pred = cross_val_predict(model, X_subset, self.y, cv=cv, n_jobs=1)
                
                # 4. Calculate CV R2
                sse = np.sum((self.y - y_pred) ** 2)
                r2 = 1 - (sse / self.sst)
                
                # 5. Apply Penalty
                # f = fraction of predictors selected
                f = len(cols) / self.n_features
                return r2 - (self.penalty * f)
                
            except Exception:
                return -np.inf

        # Parallelize the loop over the population
        # Note: inner n_jobs for cross_val_predict is 1 to avoid over-subscription
        scores = Parallel(n_jobs=self.n_jobs)(
            delayed(_eval_ind)(ind) for ind in population
        )
        return np.array(scores)

    def select_parents(self, population, fitness):
        """
        Tournament Selection (Vectorized).
        Selects parents for the next generation.
        """
        # Tournament size
        k = 3
        
        # Create indices for tournaments: shape (pop_size, k)
        # We run 'pop_size' tournaments to pick 'pop_size' parents
        tournament_indices = np.random.randint(0, self.pop_size, size=(self.pop_size, k))
        
        # Get fitness values of competitors
        tournament_fitness = fitness[tournament_indices]
        
        # Find the winner (index with max fitness) for each tournament
        winners_local_idx = np.argmax(tournament_fitness, axis=1)
        
        # Map back to global population indices
        winners_global_idx = tournament_indices[np.arange(self.pop_size), winners_local_idx]
        
        return population[winners_global_idx]

    def crossover(self, parents):
        """
        Uniform Crossover (Vectorized).
        """
        # Split parents into two halves
        parentsA = parents[::2]
        parentsB = parents[1::2]
        
        # If odd number of parents, trim the last one for crossover pairing
        min_len = min(len(parentsA), len(parentsB))
        parentsA = parentsA[:min_len]
        parentsB = parentsB[:min_len]
        
        # 1. Decide which pairs undergo crossover
        do_crossover = np.random.rand(min_len) < self.crossover_rate
        
        # 2. Create a random mask for swapping genes (Uniform Crossover)
        # Shape: (min_len, n_features)
        swap_mask = np.random.rand(min_len, self.n_features) < 0.5
        
        # Only apply swap mask where do_crossover is True
        # Broadcast do_crossover to match (min_len, n_features)
        final_mask = swap_mask & do_crossover[:, np.newaxis]
        
        # 3. Create offspring
        offspringA = np.where(final_mask, parentsB, parentsA)
        offspringB = np.where(final_mask, parentsA, parentsB)
        
        # 4. Combine
        offspring = np.vstack((offspringA, offspringB))
        
        # If we had an odd number, append the leftover parent
        if len(parents) % 2 != 0:
            offspring = np.vstack((offspring, parents[-1]))
            
        return offspring

    def mutate(self, offspring):
        """
        Bit-flip Mutation (Vectorized).
        """
        # Create boolean mask of genes to flip
        mutation_mask = np.random.rand(*offspring.shape) < self.mutation_rate
        
        # XOR with 1 flips 0->1 and 1->0
        return offspring ^ mutation_mask.astype(int)

    def run(self):
        population = self.init_population()
        best_overall_genome = None
        best_overall_fitness = -np.inf

        for gen in range(self.n_gen):
            fitness = self.evaluate_fitness(population)
            
            # Check for new best
            max_idx = np.argmax(fitness)
            if fitness[max_idx] > best_overall_fitness:
                best_overall_fitness = fitness[max_idx]
                best_overall_genome = population[max_idx].copy()
            
            if self.verbose:
                print(f"Generation {gen}: Best Fitness {best_overall_fitness:.4f}")
                
            # Evolution cycle
            parents = self.select_parents(population, fitness)
            offspring = self.crossover(parents)
            population = self.mutate(offspring)
            
            # Elitism: Ensure best solution survives
            # Replace random individual with best_overall
            replace_idx = np.random.randint(0, self.pop_size)
            population[replace_idx] = best_overall_genome

        return best_overall_genome, best_overall_fitness

def select(X, y, model_class=None, n_gen=20, pop_size=50, 
           mutation_rate=0.01, crossover_rate=0.5, penalty=0.0, 
           n_jobs=-1, verbose=False):
    """
    Selects important features using a Genetic Algorithm.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        The training input samples.
    y : array-like of shape (n_samples,)
        The target values.
    model_class : class, optional (default=LinearRegression)
        The model class to use for evaluation. Must follow scikit-learn API.
    n_gen : int, optional (default=20)
        Number of generations to run.
    pop_size : int, optional (default=50)
        Size of the population.
    mutation_rate : float, optional (default=0.01)
        Probability of mutation per gene.
    crossover_rate : float, optional (default=0.5)
        Probability of crossover per pair.
    penalty : float, optional (default=0.0)
        Penalty for model complexity (lambda).
        Fitness = CV_R2 - penalty * (n_selected / n_features).
    n_jobs : int, optional (default=-1)
        Number of parallel jobs to run. -1 means using all processors.
    verbose : bool, optional (default=False)
        If True, prints progress.

    Returns
    -------
    dict
        Dictionary containing:
        - 'best_model': Fitted model on the best subset.
        - 'best_subset': List of booleans indicating selected features.
        - 'features_selected': Indices of selected features.
        - 'fitness': Best fitness score achieved.
    
    Examples
    --------
    >>> from GA import select
    >>> import numpy as np
    >>> X = np.random.rand(100, 10)
    >>> y = X[:, 0] + X[:, 1]  # Depends only on first 2 columns
    >>> result = select(X, y, n_gen=10, verbose=True)
    >>> print(result['features_selected'])
    """
    
    # Defaults
    if model_class is None:
        model_class = LinearRegression
        
    # Input validation
    X = np.asarray(X)
    y = np.asarray(y)
    
    # Instantiate and Run GA
    ga = GeneticSelector(X, y, model_class, n_gen, pop_size, 
                         mutation_rate, crossover_rate, cv_folds=5, 
                         penalty=penalty, n_jobs=n_jobs, verbose=verbose)
    
    best_genome, best_fitness = ga.run()
    
    # Prepare Output
    selected_indices = np.where(best_genome == 1)[0]
    best_subset = best_genome.astype(bool).tolist()
    
    # Fit final model on the best subset
    if len(selected_indices) > 0:
        final_model = model_class()
        final_model.fit(X[:, selected_indices], y)
    else:
        final_model = None
        
    return {
        "best_model": final_model,
        "best_subset": best_subset,
        "features_selected": selected_indices.tolist(),
        "fitness": best_fitness
    }