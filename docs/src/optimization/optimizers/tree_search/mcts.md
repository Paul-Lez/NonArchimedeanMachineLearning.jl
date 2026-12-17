# Mcts

Use the experimental flattened search with `MCTSConfig(use_flattened_tree = true)`.
It uses `BestLoss` to choose the child whose subtree has the lowest evaluated
loss. The configured value transform supplies the scores for UCB1 during search.

```@autodocs
Modules = [NonArchimedeanMachineLearning]
Pages   = ["optimization/optimizers/tree_search/mcts.jl"]
```
