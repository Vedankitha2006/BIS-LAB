# Gene Expression Algorithm for Data Mining
# Feature Selection using Iris Dataset

import numpy as np
import random

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# GEA parameters
POP_SIZE = 10
GENES = X.shape[1]
GENERATIONS = 20
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8

# Generate random chromosomes (1 = selected, 0 = not selected)
population = [
    np.random.randint(0, 2, GENES)
    for _ in range(POP_SIZE)
]

# Ensure at least one feature is selected
for chromosome in population:
    if np.sum(chromosome) == 0:
        chromosome[random.randrange(GENES)] = 1

# Fitness function
def fitness(chromosome):
    selected = np.where(chromosome == 1)[0]

    if len(selected) == 0:
        return 0

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train[:, selected], y_train)

    predictions = model.predict(X_test[:, selected])
    accuracy = accuracy_score(y_test, predictions)

    # Reward accuracy and fewer selected features
    score = accuracy - 0.01 * len(selected)

    return score

# Gene expression algorithm
for generation in range(GENERATIONS):

    scores = [fitness(ch) for ch in population]

    # Select best chromosomes
    sorted_indices = np.argsort(scores)[::-1]
    population = [population[i].copy() for i in sorted_indices]

    new_population = [population[0].copy()]

    while len(new_population) < POP_SIZE:

        parent1 = random.choice(population[:5])
        parent2 = random.choice(population[:5])

        child = parent1.copy()

        # Crossover
        if random.random() < CROSSOVER_RATE:
            point = random.randint(1, GENES - 1)
            child[point:] = parent2[point:]

        # Mutation
        for i in range(GENES):
            if random.random() < MUTATION_RATE:
                child[i] = 1 - child[i]

        if np.sum(child) == 0:
            child[random.randrange(GENES)] = 1

        new_population.append(child)

    population = new_population

    print("Generation:", generation + 1,
          "Best Fitness:", round(max(scores), 4))

# Best chromosome
final_scores = [fitness(ch) for ch in population]
best = population[np.argmax(final_scores)]

selected_features = np.where(best == 1)[0]

print("\nBest Feature Selection:")
print(best)

print("\nSelected Features:")
for i in selected_features:
    print(iris.feature_names[i])

# Final classification
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train[:, selected_features], y_train)

predictions = model.predict(X_test[:, selected_features])

print("\nFinal Accuracy:",
      accuracy_score(y_test, predictions) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))