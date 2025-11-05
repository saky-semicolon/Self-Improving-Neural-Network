"""
Evolutionary Strategies for Neural Architecture Search.

This module implements evolutionary algorithms for automatically discovering
and optimizing neural network architectures.
"""

from typing import List, Dict, Tuple, Optional, Any, Callable
import random
import copy
import numpy as np
import torch
import torch.nn as nn

from ..models.prototypical import AdaptivePrototypicalNetwork
from ..utils.config import EvolutionConfig
from ..utils.logging import get_logger

logger = get_logger(__name__)


class Individual:
    """
    Represents an individual in the evolutionary population.
    
    Each individual contains a model architecture and its fitness score.
    """
    
    def __init__(self, model: nn.Module, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.fitness = None
        self.age = 0
        self.parent_ids = []
        
        # Track architectural features
        self.architecture_hash = self._compute_architecture_hash()
    
    def _compute_architecture_hash(self) -> str:
        """Compute a hash representing the architecture."""
        if hasattr(self.model, 'config') and hasattr(self.model.config, 'hidden_channels'):
            channels = self.model.config.hidden_channels
            return f"channels_{'-'.join(map(str, channels))}"
        return "unknown"
    
    def get_parameter_count(self) -> int:
        """Get total number of parameters in the model."""
        return sum(p.numel() for p in self.model.parameters())
    
    def clone(self) -> 'Individual':
        """Create a deep copy of this individual."""
        model_copy = copy.deepcopy(self.model)
        config_copy = copy.deepcopy(self.config)
        
        new_individual = Individual(model_copy, config_copy)
        new_individual.fitness = self.fitness
        new_individual.age = self.age
        new_individual.parent_ids = self.parent_ids.copy()
        
        return new_individual


class EvolutionaryStrategy:
    """
    Main evolutionary strategy class for neural architecture search.
    
    Implements genetic operations like mutation, crossover, and selection
    to evolve neural network architectures.
    """
    
    def __init__(self, 
                 config: EvolutionConfig,
                 fitness_evaluator: Callable[[nn.Module], float],
                 seed: Optional[int] = None):
        """
        Initialize evolutionary strategy.
        
        Args:
            config: Evolution configuration
            fitness_evaluator: Function to evaluate model fitness
            seed: Random seed for reproducibility
        """
        self.config = config
        self.fitness_evaluator = fitness_evaluator
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        
        # Evolution parameters
        self.population_size = config.population_size
        self.generations = config.generations
        self.mutation_rate = config.mutation_rate
        self.crossover_rate = config.crossover_rate
        
        # Population management
        self.population: List[Individual] = []
        self.generation = 0
        self.best_individual = None
        self.evolution_history = []
        
        logger.info(f"Evolutionary strategy initialized with population size {self.population_size}")
    
    def initialize_population(self, base_model: AdaptivePrototypicalNetwork) -> None:
        """
        Initialize the population with variations of the base model.
        
        Args:
            base_model: Base model to create population from
        """
        logger.info("Initializing population...")
        
        self.population = []
        
        # Add the base model as first individual
        base_individual = Individual(base_model, base_model.config.to_dict())
        self.population.append(base_individual)
        
        # Create mutations of the base model
        for i in range(self.population_size - 1):
            mutated_model = base_model.mutate_architecture(
                mutation_type=random.choice(["channels", "depth"])
            )
            individual = Individual(mutated_model, mutated_model.config.to_dict())
            individual.parent_ids = [0]  # Derived from base model
            self.population.append(individual)
        
        logger.info(f"Population initialized with {len(self.population)} individuals")
    
    def evaluate_population(self) -> None:
        """Evaluate fitness of all individuals in the population."""
        logger.info(f"Evaluating population (generation {self.generation})...")
        
        for i, individual in enumerate(self.population):
            if individual.fitness is None:  # Only evaluate if not already evaluated
                try:
                    fitness = self.fitness_evaluator(individual.model)
                    individual.fitness = fitness
                    
                    # Update best individual
                    if self.best_individual is None or fitness > self.best_individual.fitness:
                        self.best_individual = individual.clone()
                    
                    logger.debug(f"Individual {i}: fitness = {fitness:.4f}")
                    
                except Exception as e:
                    logger.warning(f"Failed to evaluate individual {i}: {e}")
                    individual.fitness = 0.0
        
        # Log generation statistics
        fitnesses = [ind.fitness for ind in self.population if ind.fitness is not None]
        if fitnesses:
            avg_fitness = np.mean(fitnesses)
            max_fitness = np.max(fitnesses)
            min_fitness = np.min(fitnesses)
            
            logger.info(
                f"Generation {self.generation}: "
                f"avg={avg_fitness:.4f}, max={max_fitness:.4f}, min={min_fitness:.4f}"
            )
            
            self.evolution_history.append({
                'generation': self.generation,
                'avg_fitness': avg_fitness,
                'max_fitness': max_fitness,
                'min_fitness': min_fitness,
                'population_size': len(self.population)
            })
    
    def selection(self, selection_method: str = "tournament") -> List[Individual]:
        """
        Select parents for the next generation.
        
        Args:
            selection_method: Method for selection ("tournament", "roulette", "rank")
            
        Returns:
            Selected parent individuals
        """
        if selection_method == "tournament":
            return self._tournament_selection()
        elif selection_method == "roulette":
            return self._roulette_selection()
        elif selection_method == "rank":
            return self._rank_selection()
        else:
            raise ValueError(f"Unknown selection method: {selection_method}")
    
    def _tournament_selection(self, tournament_size: int = 3) -> List[Individual]:
        """Tournament selection method."""
        parents = []
        
        # Select enough parents for reproduction
        n_parents = max(2, self.population_size // 2)
        
        for _ in range(n_parents):
            # Select random individuals for tournament
            tournament = random.sample(self.population, min(tournament_size, len(self.population)))
            
            # Select best individual from tournament
            winner = max(tournament, key=lambda x: x.fitness or 0.0)
            parents.append(winner)
        
        return parents
    
    def _roulette_selection(self) -> List[Individual]:
        """Roulette wheel selection method."""
        fitnesses = np.array([ind.fitness or 0.0 for ind in self.population])
        
        # Handle negative fitness values
        min_fitness = np.min(fitnesses)
        if min_fitness < 0:
            fitnesses = fitnesses - min_fitness
        
        # Compute probabilities
        total_fitness = np.sum(fitnesses)
        if total_fitness == 0:
            # If all fitness values are zero, use uniform selection
            probabilities = np.ones(len(self.population)) / len(self.population)
        else:
            probabilities = fitnesses / total_fitness
        
        # Select parents
        n_parents = max(2, self.population_size // 2)
        parent_indices = np.random.choice(len(self.population), size=n_parents, p=probabilities)
        
        return [self.population[i] for i in parent_indices]
    
    def _rank_selection(self) -> List[Individual]:
        """Rank-based selection method."""
        # Sort population by fitness
        sorted_pop = sorted(self.population, key=lambda x: x.fitness or 0.0, reverse=True)
        
        # Select top performers as parents
        n_parents = max(2, self.population_size // 2)
        return sorted_pop[:n_parents]
    
    def crossover(self, parent1: Individual, parent2: Individual) -> Individual:
        """
        Create offspring through crossover of two parents.
        
        Args:
            parent1: First parent
            parent2: Second parent
            
        Returns:
            Offspring individual
        """
        if (isinstance(parent1.model, AdaptivePrototypicalNetwork) and
            isinstance(parent2.model, AdaptivePrototypicalNetwork)):
            
            # Use model's crossover method
            offspring_model = parent1.model.crossover_architecture(parent2.model)
            
            # Create new individual
            offspring = Individual(offspring_model, offspring_model.config.to_dict())
            offspring.parent_ids = [id(parent1), id(parent2)]
            
            return offspring
        else:
            # Fallback: return copy of first parent
            logger.warning("Crossover not supported for this model type, returning parent copy")
            return parent1.clone()
    
    def mutate(self, individual: Individual) -> Individual:
        """
        Mutate an individual.
        
        Args:
            individual: Individual to mutate
            
        Returns:
            Mutated individual
        """
        if isinstance(individual.model, AdaptivePrototypicalNetwork):
            # Use model's mutation method
            mutation_type = random.choice(["channels", "depth"])
            mutated_model = individual.model.mutate_architecture(mutation_type)
            
            # Create new individual
            mutated = Individual(mutated_model, mutated_model.config.to_dict())
            mutated.parent_ids = [id(individual)]
            
            return mutated
        else:
            # Fallback: return copy of original
            logger.warning("Mutation not supported for this model type, returning copy")
            return individual.clone()
    
    def reproduce(self, parents: List[Individual]) -> List[Individual]:
        """
        Create next generation through reproduction.
        
        Args:
            parents: Parent individuals
            
        Returns:
            Offspring individuals
        """
        offspring = []
        
        # Keep best individuals (elitism)
        elite_size = max(1, int(0.1 * self.population_size))
        elite = sorted(parents, key=lambda x: x.fitness or 0.0, reverse=True)[:elite_size]
        offspring.extend([ind.clone() for ind in elite])
        
        # Generate offspring through crossover and mutation
        while len(offspring) < self.population_size:
            if len(parents) >= 2 and random.random() < self.crossover_rate:
                # Crossover
                parent1, parent2 = random.sample(parents, 2)
                child = self.crossover(parent1, parent2)
            else:
                # Clone parent
                parent = random.choice(parents)
                child = parent.clone()
            
            # Apply mutation
            if random.random() < self.mutation_rate:
                child = self.mutate(child)
            
            child.age = 0  # Reset age for new offspring
            child.fitness = None  # Will be evaluated later
            offspring.append(child)
        
        return offspring[:self.population_size]
    
    def evolve(self) -> Individual:
        """
        Run the complete evolutionary process.
        
        Returns:
            Best individual found
        """
        logger.info(f"Starting evolution for {self.generations} generations")
        
        for generation in range(self.generations):
            self.generation = generation
            
            # Evaluate current population
            self.evaluate_population()
            
            # Select parents
            parents = self.selection()
            
            # Create next generation
            self.population = self.reproduce(parents)
            
            # Age existing individuals
            for individual in self.population:
                individual.age += 1
            
            # Log progress
            if self.best_individual:
                logger.info(
                    f"Generation {generation + 1}/{self.generations}: "
                    f"Best fitness = {self.best_individual.fitness:.4f}"
                )
        
        # Final evaluation
        self.evaluate_population()
        
        logger.info("Evolution completed")
        logger.info(f"Best fitness achieved: {self.best_individual.fitness:.4f}")
        
        return self.best_individual
    
    def get_diversity_metrics(self) -> Dict[str, float]:
        """
        Compute population diversity metrics.
        
        Returns:
            Dictionary with diversity metrics
        """
        if not self.population:
            return {}
        
        # Architecture diversity
        architectures = [ind.architecture_hash for ind in self.population]
        unique_architectures = len(set(architectures))
        architecture_diversity = unique_architectures / len(self.population)
        
        # Parameter count diversity
        param_counts = [ind.get_parameter_count() for ind in self.population]
        param_std = np.std(param_counts) if param_counts else 0.0
        param_mean = np.mean(param_counts) if param_counts else 0.0
        param_diversity = param_std / param_mean if param_mean > 0 else 0.0
        
        # Fitness diversity
        fitnesses = [ind.fitness for ind in self.population if ind.fitness is not None]
        fitness_std = np.std(fitnesses) if fitnesses else 0.0
        fitness_mean = np.mean(fitnesses) if fitnesses else 0.0
        fitness_diversity = fitness_std / fitness_mean if fitness_mean > 0 else 0.0
        
        return {
            'architecture_diversity': architecture_diversity,
            'parameter_diversity': param_diversity,
            'fitness_diversity': fitness_diversity,
            'unique_architectures': unique_architectures,
            'total_individuals': len(self.population)
        }
    
    def save_evolution_state(self, path: str) -> None:
        """Save evolution state to file."""
        state = {
            'generation': self.generation,
            'evolution_history': self.evolution_history,
            'best_individual_fitness': self.best_individual.fitness if self.best_individual else None,
            'best_individual_config': self.best_individual.config if self.best_individual else None,
            'diversity_metrics': self.get_diversity_metrics()
        }
        
        import json
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)
        
        logger.info(f"Evolution state saved to {path}")


class NSGA2(EvolutionaryStrategy):
    """
    Non-dominated Sorting Genetic Algorithm II for multi-objective optimization.
    
    Optimizes for multiple objectives like accuracy and model size simultaneously.
    """
    
    def __init__(self, 
                 config: EvolutionConfig,
                 fitness_evaluators: List[Callable[[nn.Module], float]],
                 objective_names: List[str],
                 seed: Optional[int] = None):
        """
        Initialize NSGA-II.
        
        Args:
            config: Evolution configuration
            fitness_evaluators: List of fitness evaluation functions
            objective_names: Names of the objectives
            seed: Random seed
        """
        # Use first evaluator for base class
        super().__init__(config, fitness_evaluators[0], seed)
        
        self.fitness_evaluators = fitness_evaluators
        self.objective_names = objective_names
        self.pareto_fronts = []
    
    def evaluate_population(self) -> None:
        """Evaluate all objectives for the population."""
        logger.info(f"Evaluating population with {len(self.fitness_evaluators)} objectives...")
        
        for i, individual in enumerate(self.population):
            if individual.fitness is None:
                objectives = []
                
                for j, evaluator in enumerate(self.fitness_evaluators):
                    try:
                        score = evaluator(individual.model)
                        objectives.append(score)
                    except Exception as e:
                        logger.warning(f"Failed to evaluate objective {j} for individual {i}: {e}")
                        objectives.append(0.0)
                
                individual.fitness = objectives  # Store as list of objectives
        
        # Perform non-dominated sorting
        self.pareto_fronts = self._non_dominated_sorting()
        
        # Log statistics
        if self.population:
            for obj_idx, obj_name in enumerate(self.objective_names):
                values = [ind.fitness[obj_idx] for ind in self.population if ind.fitness is not None]
                if values:
                    logger.info(f"{obj_name}: avg={np.mean(values):.4f}, max={np.max(values):.4f}")
    
    def _non_dominated_sorting(self) -> List[List[Individual]]:
        """Perform non-dominated sorting of the population."""
        fronts = []
        domination_counts = {}
        dominated_solutions = {}
        
        # Initialize
        for individual in self.population:
            domination_counts[id(individual)] = 0
            dominated_solutions[id(individual)] = []
        
        # Compare all pairs
        for i, ind1 in enumerate(self.population):
            for j, ind2 in enumerate(self.population):
                if i != j:
                    if self._dominates(ind1, ind2):
                        dominated_solutions[id(ind1)].append(ind2)
                    elif self._dominates(ind2, ind1):
                        domination_counts[id(ind1)] += 1
        
        # First front
        first_front = []
        for individual in self.population:
            if domination_counts[id(individual)] == 0:
                first_front.append(individual)
        
        fronts.append(first_front)
        
        # Subsequent fronts
        current_front = 0
        while len(fronts[current_front]) > 0:
            next_front = []
            
            for individual in fronts[current_front]:
                for dominated in dominated_solutions[id(individual)]:
                    domination_counts[id(dominated)] -= 1
                    if domination_counts[id(dominated)] == 0:
                        next_front.append(dominated)
            
            if next_front:
                fronts.append(next_front)
            current_front += 1
        
        return fronts[:-1]  # Remove empty last front
    
    def _dominates(self, ind1: Individual, ind2: Individual) -> bool:
        """Check if individual 1 dominates individual 2."""
        if ind1.fitness is None or ind2.fitness is None:
            return False
        
        # ind1 dominates ind2 if it's better in at least one objective
        # and not worse in any objective
        better_in_any = False
        worse_in_any = False
        
        for obj1, obj2 in zip(ind1.fitness, ind2.fitness):
            if obj1 > obj2:
                better_in_any = True
            elif obj1 < obj2:
                worse_in_any = True
        
        return better_in_any and not worse_in_any
    
    def selection(self, selection_method: str = "nsga2") -> List[Individual]:
        """NSGA-II selection based on Pareto fronts and crowding distance."""
        selected = []
        
        for front in self.pareto_fronts:
            if len(selected) + len(front) <= self.population_size // 2:
                selected.extend(front)
            else:
                # Need to select subset based on crowding distance
                remaining_slots = self.population_size // 2 - len(selected)
                crowding_distances = self._calculate_crowding_distance(front)
                
                # Sort by crowding distance (descending)
                sorted_front = sorted(zip(front, crowding_distances), 
                                    key=lambda x: x[1], reverse=True)
                
                selected.extend([ind for ind, _ in sorted_front[:remaining_slots]])
                break
        
        return selected
    
    def _calculate_crowding_distance(self, front: List[Individual]) -> List[float]:
        """Calculate crowding distance for individuals in a front."""
        if len(front) <= 2:
            return [float('inf')] * len(front)
        
        distances = [0.0] * len(front)
        n_objectives = len(self.objective_names)
        
        for obj_idx in range(n_objectives):
            # Sort by objective value
            sorted_indices = sorted(range(len(front)), 
                                  key=lambda i: front[i].fitness[obj_idx])
            
            # Set boundary points to infinity
            distances[sorted_indices[0]] = float('inf')
            distances[sorted_indices[-1]] = float('inf')
            
            # Calculate distances for intermediate points
            obj_range = (front[sorted_indices[-1]].fitness[obj_idx] - 
                        front[sorted_indices[0]].fitness[obj_idx])
            
            if obj_range > 0:
                for i in range(1, len(front) - 1):
                    idx = sorted_indices[i]
                    distances[idx] += (
                        (front[sorted_indices[i+1]].fitness[obj_idx] - 
                         front[sorted_indices[i-1]].fitness[obj_idx]) / obj_range
                    )
        
        return distances
