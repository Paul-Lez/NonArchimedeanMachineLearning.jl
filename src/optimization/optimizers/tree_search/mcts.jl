"""
Monte Carlo Tree Search optimizer for non-Archimedean polydisc search spaces.
"""

##################################################
# MCTS Node Structure
##################################################

@doc raw"""
    MCTSNode{S,T,N}

A node in the MCTS search tree.

# Fields
- `polydisc::ValuationPolydisc{S,T,N}`: The polydisc at this node
- `parent::Union{MCTSNode{S,T,N}, Nothing}`: Parent node (nothing for root)
- `children::Vector{MCTSNode{S,T,N}}`: Child nodes that have been expanded
- `visits::Int`: Number of times this node has been visited
- `total_value::Float64`: Sum of all values backpropagated through this node
- `is_expanded::Bool`: Whether this node's children have been generated
- `min_loss::Float64`: Minimum raw loss seen in this node's subtree
- `is_terminal::Bool`: True if expansion produces no children (precision limit reached)
- `is_solved::Bool`: True if terminal, or expanded with all children solved
- `proven_value::Float64`: Exact value once solved (NaN if unsolved)
- `unsolved_children_count::Int`: Number of children not yet marked solved
"""
mutable struct MCTSNode{S, T, N}
    polydisc::ValuationPolydisc{S, T, N}
    parent::Union{MCTSNode{S, T, N}, Nothing}
    children::Vector{MCTSNode{S, T, N}}
    visits::Int
    total_value::Float64
    is_expanded::Bool
    min_loss::Float64  # Minimum raw loss seen in this node's subtree
    is_terminal::Bool          # true if expansion produces no children (leaf of the polydisc tree)
    is_solved::Bool            # true if terminal, or expanded with all children solved
    proven_value::Float64      # exact value once solved (NaN if unsolved)
    unsolved_children_count::Int  # number of children not yet marked solved
end

@doc raw"""
    get_children(node::MCTSNode)
Get the children of a node.
"""
function get_children(node::MCTSNode)
    return node.children
end

@doc raw"""
    get_parent(node::MCTSNode)
Get the parent of a node.
"""
function get_parent(node::MCTSNode)
    return node.parent
end 

function set_parent(node::MCTSNode, parent::Union{MCTSNode, Nothing})
    node.parent = parent
end

@doc raw"""
    MCTSNode(polydisc::ValuationPolydisc{S,T,N}, parent=nothing) where {S,T,N}

Create a new MCTS node with the given polydisc and optional parent.
"""
function MCTSNode(polydisc::ValuationPolydisc{S, T, N}, parent = nothing) where {S, T, N}
    return MCTSNode{S, T, N}(
        polydisc,
        parent,
        MCTSNode{S, T, N}[],
        0,
        0.0,
        false,
        Inf,
        false,   # is_terminal
        false,   # is_solved
        NaN,     # proven_value
        0        # unsolved_children_count
    )
end

@doc raw"""
    average_value(node::MCTSNode)

Compute the average value of a node (total_value / visits).
Returns 0.0 if node has not been visited.
"""
function average_value(node::MCTSNode)
    return node.visits > 0 ? node.total_value / node.visits : 0.0
end

##################################################
# MCTS Configuration
##################################################

@doc raw"""
    SelectionMode

Enum for MCTS child selection strategy after simulations complete.

# Values
- `VisitCount`: Select child with highest visit count (standard MCTS)
- `BestValue`: Select child leading to best average value in tree (greedy MCTS)
- `BestLoss`: Select child leading to leaf with minimum raw loss (greedy, ignores visit averaging)
"""
@enum SelectionMode VisitCount BestValue BestLoss

@doc raw"""
    MCTSConfig

Configuration parameters for the MCTS optimizer.

# Fields
- `num_simulations::Int`: Number of MCTS simulations to run per step
- `exploration_constant::Float64`: UCB1 exploration constant (usually √2 ≈ 1.41)
- `degree::Int`: Degree for child polydisc generation (passed to `children` function)
- `max_children::Union{Int, Nothing}`: Maximum number of children to consider per expansion (nothing = all)
- `strict::Bool`: If true, use single-branch descent; if false, use full children
- `start_branch::Int`: Branch to descend along first in strict mode
- `value_transform::Function`: Transform from loss to value (default: sigmoid_transform())
- `selection_mode::SelectionMode`: Strategy for selecting the next step
  (`VisitCount`, `BestValue`, or `BestLoss`)
- `persist_tree::Bool`: If true, reuse the subtree rooted at the selected child
  across steps (default: true)
- `use_flattened_tree::Bool`: Run the experimental flattened search with `BestLoss`
"""
struct MCTSConfig <: AbstractOptimConfig
    num_simulations::Int
    exploration_constant::Float64
    degree::Int
    max_children::Union{Int, Nothing}
    strict::Bool
    start_branch::Int
    value_transform::Function
    selection_mode::SelectionMode
    persist_tree::Bool
    use_flattened_tree::Bool
end

function MCTSConfig(
        num_simulations, exploration_constant, degree, max_children, strict,
        start_branch, value_transform, selection_mode, persist_tree
)
    return MCTSConfig(
        num_simulations, exploration_constant, degree, max_children, strict,
        start_branch, value_transform, selection_mode, persist_tree, false
    )
end

@doc raw"""
    MCTSConfig(; kwargs...)

Create an MCTS configuration with default settings.

# Keyword Arguments
- `num_simulations::Int=100`: Number of simulations per step
- `exploration_constant::Float64=1.41`: UCB1 exploration constant
- `degree::Int=1`: Child generation degree
- `max_children::Union{Int, Nothing}=nothing`: Max children to consider (nothing = all)
- `strict::Bool=false`: Whether to use single-branch descent
- `start_branch::Int=1`: Branch to descend along first in strict mode
- `value_transform::Function=sigmoid_transform()`: Loss to value transformation (see `sigmoid_transform`, `tanh_transform`, `negation_transform`)
- `selection_mode::SelectionMode`: Child selection strategy. Defaults to `VisitCount`
  for the standard search and `BestLoss` for the flattened search.
- `persist_tree::Bool=true`: If true, reuse subtree across optimization steps
- `use_flattened_tree::Bool=false`: Enable the flattened search prototype, which requires `BestLoss`
"""
function MCTSConfig(;
        num_simulations::Int = 100,
        exploration_constant::Float64 = 1.41,
        degree::Int = 1,
        max_children::Union{Int, Nothing} = nothing,
        strict::Bool = false,
        start_branch::Int = 1,
        value_transform::Function = DEFAULT_VALUE_TRANSFORM,
        use_flattened_tree::Bool = false,
        selection_mode::SelectionMode = use_flattened_tree ? BestLoss : VisitCount,
        persist_tree::Bool = true
)
    @req start_branch >= 1 "start_branch must be positive"
    return MCTSConfig(
        num_simulations,
        exploration_constant,
        degree,
        max_children,
        strict,
        start_branch,
        value_transform,
        selection_mode,
        persist_tree,
        use_flattened_tree
    )
end

##################################################
# MCTS State (for tracking across optimization steps)
##################################################

@doc raw"""
    MCTSState{S,T,N}

State maintained across MCTS optimization steps.

# Fields
- `root::MCTSNode{S,T,N}`: The current root node of the search tree
- `next_branch::Int`: Next branch index for strict mode
- `step_count::Int`: Number of optimization steps taken
"""
mutable struct MCTSState{S, T, N}
    root::MCTSNode{S, T, N}
    next_branch::Int
    step_count::Int
end

##################################################
# UCB1 Selection
##################################################

@doc raw"""
    ucb1_score(node::MCTSNode, parent_visits::Int, exploration_constant::Float64)

Compute the UCB1 score for a node.

UCB1(node) = average_value(node) + c * √(ln(parent_visits) / node_visits)

Higher scores indicate nodes that should be explored (either high value or underexplored).
"""
function ucb1_score(node::MCTSNode, parent_visits::Int, exploration_constant::Float64)
    if node.visits == 0
        return Inf  # Unvisited nodes have infinite priority
    end
    exploitation = average_value(node)
    exploration = exploration_constant * sqrt(log(parent_visits) / node.visits)
    return exploitation + exploration
end

@doc raw"""
    select_child(node::MCTSNode, exploration_constant::Float64)

Select the child with the highest UCB1 score.
"""
function select_child(node::MCTSNode, exploration_constant::Float64)
    @assert !isempty(get_children(node)) "Cannot select from node with no children"

    best_score = -Inf
    best_child = nothing

    for child in get_children(node)
        if child.is_solved
            # Solved children use proven_value directly (no exploration bonus)
            score = child.proven_value
        else
            score = ucb1_score(child, node.visits, exploration_constant)
        end
        if score > best_score
            best_score = score
            best_child = child
        end
    end

    return best_child
end

##################################################
# MCTS Core Operations
##################################################

@doc raw"""
    expand_node!(node::MCTSNode{S,T,N}, config::MCTSConfig) where {S,T,N}

Expand a node by generating its child polydiscs.

Uses the same children generation as greedy/gradient descent.
"""
function expand_node!(node::MCTSNode{S, T, N}, config::MCTSConfig) where {S, T, N}
    if node.is_expanded
        return
    end

    for polydisc in _mcts_child_polydiscs(node.polydisc, config)
        child_node = MCTSNode(polydisc, node)
        push!(get_children(node), child_node)
    end

    node.is_expanded = true

    # Terminal detection: no children means precision limit reached
    if isempty(get_children(node))
        node.is_terminal = true
        node.is_solved = true
        # proven_value will be set by the caller after evaluating the loss
    end

    node.unsolved_children_count = length(get_children(node))
end

function _mcts_child_polydiscs(polydisc::ValuationPolydisc, config::MCTSConfig)
    # Strict MCTS uses degree-one refinements across all coordinates.
    child_polydiscs = children(polydisc, config.strict ? 1 : config.degree)
    max_children = config.max_children
    if !isnothing(max_children) && length(child_polydiscs) > max_children
        indices = randperm(length(child_polydiscs))[1:max_children]
        return child_polydiscs[indices]
    end
    return child_polydiscs
end

@doc raw"""
    select_path(root::MCTSNode, exploration_constant::Float64)

Select a path from root to a leaf node using UCB1.

Returns the leaf node reached by following UCB1 selections.
"""
function select_path(root::MCTSNode, exploration_constant::Float64)
    node = root

    while node.is_expanded && !isempty(get_children(node)) && !node.is_solved
        node = select_child(node, exploration_constant)
    end

    return node
end

@doc raw"""
    evaluate_node(node::MCTSNode{S,T,N}, loss::Loss, config::MCTSConfig) where {S,T,N}

Evaluate a node using the loss function.

Returns the transformed value (by default, -loss).
"""
function evaluate_node(node::MCTSNode{S, T, N}, loss::Loss, config::MCTSConfig) where {
        S, T, N}
    # Evaluate the loss at this polydisc
    loss_value = loss.eval([node.polydisc])[1]
    # Transform to value (higher is better for MCTS)
    return config.value_transform(loss_value)
end

@doc raw"""
    backpropagate!(node::MCTSNode, value::Float64)

Backpropagate a value from a leaf node up to the root.

Updates visits and total_value for all nodes on the path.
"""
function backpropagate!(node::MCTSNode, value::Float64, loss_value::Float64 = NaN)
    current = node
    while !isnothing(current)
        current.visits += 1
        current.total_value += value
        if !isnan(loss_value) && loss_value < current.min_loss
            current.min_loss = loss_value
        end
        current = current.parent
    end
end

##################################################
# Solved Status Propagation
##################################################

@doc raw"""
    check_solved!(node::MCTSNode)

Check if a node should be marked as solved based on its children's status.
A node is solved when it is expanded AND all children are solved.
Sets `proven_value` to the max of children's `proven_values` (single-agent: maximize value = minimize loss).

Returns `true` if the node was newly marked as solved.

# Note on max_children
When `max_children` is set in MCTSConfig, only a random subset of children is generated.
Currently, a node with sampled children can still be marked solved. This is a known
limitation — to fix, add an `is_fully_expanded` field and gate solved status on it.
"""
function check_solved!(node::MCTSNode)
    if node.is_solved || !node.is_expanded
        return false
    end
    if node.unsolved_children_count > 0
        return false
    end
    node.is_solved = true
    node.proven_value = maximum(child.proven_value for child in get_children(node))
    return true
end

@doc raw"""
    propagate_solved_up!(node::MCTSNode)

Starting from a solved node, walk up the parent chain decrementing each ancestor's
`unsolved_children_count` and checking if the ancestor becomes solved.
Stops as soon as a parent is not newly solved.
"""
function propagate_solved_up!(node::MCTSNode)
    child = node
    current = get_parent(node)
    while !isnothing(current)
        if !child.is_solved || current.is_solved
            break
        end
        current.unsolved_children_count -= 1
        if !check_solved!(current)
            break
        end
        child = current
        current = current.parent
    end
end

##################################################
# Main MCTS Algorithm
##################################################

@doc raw"""
    mcts_search(root::MCTSNode{S,T,N}, loss::Loss, config::MCTSConfig) where {S,T,N}

Run MCTS from a root node and return the best child.

Performs `config.num_simulations` iterations of:
1. Selection: Follow UCB1 to a leaf
2. Expansion: Expand the leaf if not terminal
3. Evaluation: Compute value using -loss
4. Backpropagation: Update all nodes on the path

Returns the selected child and whether the root has converged.
"""
function mcts_search(root::MCTSNode{S, T, N}, loss::Loss, config::MCTSConfig) where {
        S, T, N}
    # Ensure root is expanded
    expand_node!(root, config)

    # Handle terminal root
    if root.is_terminal
        loss_value = loss.eval([root.polydisc])[1]
        root.proven_value = config.value_transform(loss_value)
        return root.polydisc, root, true
    end

    if isempty(root.children)
        # No children to explore, return root polydisc
        return root.polydisc, root, true
    end

    for _ in 1:config.num_simulations
        # Early exit if root is fully solved
        if root.is_solved
            break
        end

        # Selection: traverse tree using UCB1 until we reach an unexpanded/solved node
        leaf = select_path(root, config.exploration_constant)

        # If we selected a solved node, skip this simulation
        if leaf.is_solved
            continue
        end

        # Expansion: expand the node if it hasn't been expanded
        if !leaf.is_expanded
            expand_node!(leaf, config)
        end

        # Handle terminal leaf: evaluate, set proven_value, propagate solved status
        if leaf.is_terminal
            if isnan(leaf.proven_value)
                loss_value = loss.eval([leaf.polydisc])[1]
                value = config.value_transform(loss_value)
                leaf.proven_value = value
                backpropagate!(leaf, value, loss_value)
            else
                backpropagate!(leaf, leaf.proven_value)
            end
            propagate_solved_up!(leaf)
            continue
        end

        # Choose a child to evaluate (if any exist), preferring unsolved unvisited children
        if !isempty(leaf.children)
            unvisited = [c for c in leaf.children if c.visits == 0 && !c.is_solved]
            if isempty(unvisited)
                unsolved = [c for c in leaf.children if !c.is_solved]
                eval_node = isempty(unsolved) ? rand(leaf.children) : rand(unsolved)
            else
                eval_node = rand(unvisited)
            end
        else
            eval_node = leaf
        end

        # Evaluation: compute value at the node
        loss_value = loss.eval([eval_node.polydisc])[1]
        value = config.value_transform(loss_value)

        # Backpropagation: update statistics up the tree
        backpropagate!(eval_node, value, loss_value)
    end

    # Select the best child according to configured selection mode
    best_child = select_best_child(root, config)

    return best_child.polydisc, best_child, root.is_terminal
end

@doc raw"""
    mcts_best_child_by_value(root::MCTSNode)

Return the child with the best average value (alternative to visit-count selection).
"""
function mcts_best_child_by_value(root::MCTSNode)
    if isempty(root.children)
        return nothing
    end
    return argmax(c -> average_value(c), root.children)
end

##################################################
# Selection Strategy Functions
##################################################

@doc raw"""
    find_best_node_in_tree(node::MCTSNode)

Recursively find the node with the best average value in the entire tree.

Returns the node with highest average_value, considering only visited nodes.
"""
function find_best_node_in_tree(node::MCTSNode)
    # If node has no visits, it can't be the best
    if node.visits == 0
        return nothing
    end

    best_node = node
    best_value = average_value(node)

    # Recursively search children
    for child in get_children(node)
        child_best = find_best_node_in_tree(child)
        if !isnothing(child_best)
            child_value = average_value(child_best)
            if child_value > best_value
                best_node = child_best
                best_value = child_value
            end
        end
    end

    return best_node
end

@doc raw"""
    trace_to_root_child(node::MCTSNode, root::MCTSNode)

Trace back from a node to find which direct child of root lies on the path.

# Arguments
- `node::MCTSNode`: The node to trace back from
- `root::MCTSNode`: The root node

# Returns
The direct child of `root` that is an ancestor of `node`, or `node` itself if it's a direct child.
Returns `nothing` if `node` is the root or not in the tree.
"""
function trace_to_root_child(node::MCTSNode, root::MCTSNode)
    # If node is root, return nothing
    if node === root
        return nothing
    end

    # Trace back to find the child of root
    current = node
    while !isnothing(current.parent) && current.parent !== root
        current = current.parent
    end

    # Check if we found a child of root
    if isnothing(current.parent)
        # Node is not in this tree
        return nothing
    else
        # current.parent === root, so current is a child of root
        return current
    end
end

@doc raw"""
    find_min_loss_node_in_tree(node::MCTSNode)

Recursively find the node with the minimum raw loss in the entire tree.

Returns the node with lowest `min_loss`, considering only visited nodes.
"""
function find_min_loss_node_in_tree(node::MCTSNode)
    if node.visits == 0
        return nothing
    end

    best_node = node
    best_loss = node.min_loss

    for child in get_children(node)
        child_best = find_min_loss_node_in_tree(child)
        if !isnothing(child_best) && child_best.min_loss < best_loss
            best_node = child_best
            best_loss = child_best.min_loss
        end
    end

    return best_node
end

@doc raw"""
    select_best_child(root::MCTSNode, config::MCTSConfig)

Select the best child of root according to the configured selection mode.

# Selection Modes
- `VisitCount`: Returns child with highest visit count (standard MCTS)
- `BestValue`: Finds node with best average value in tree, returns root's child leading to it (greedy)
- `BestLoss`: Finds leaf with minimum raw loss, returns root's child leading to it

# Arguments
- `root::MCTSNode`: The root node with expanded children
- `config::MCTSConfig`: Configuration specifying selection mode

# Returns
The selected child node.
"""
function select_best_child(root::MCTSNode, config::MCTSConfig)
    if isempty(root.children)
        error("Cannot select from node with no children")
    end

    # If root is solved, select child with best proven value
    if root.is_solved
        return argmax(c -> c.proven_value, root.children)
    end

    if config.selection_mode == VisitCount
        # Standard MCTS: select most visited child
        return argmax(c -> c.visits, root.children)
    elseif config.selection_mode == BestValue
        # Greedy MCTS: find best node in tree, trace back to root's child
        best_node = find_best_node_in_tree(root)

        if isnothing(best_node)
            # Fallback: no visited nodes, select first child
            return root.children[1]
        end

        # If best node is a direct child, return it
        if get_parent(best_node) === root
            return best_node
        end

        # Otherwise, trace back to find which child of root leads to best_node
        root_child = trace_to_root_child(best_node, root)

        if isnothing(root_child)
            # Fallback: best_node is root itself or not in tree, select best direct child
            return argmax(c -> average_value(c), root.children)
        end

        return root_child

    elseif config.selection_mode == BestLoss
        # Greedy MCTS: find node with minimum raw loss, trace back to root's child
        min_node = find_min_loss_node_in_tree(root)

        if isnothing(min_node)
            return root.children[1]
        end

        if get_parent(min_node) === root
            return min_node
        end

        root_child = trace_to_root_child(min_node, root)

        if isnothing(root_child)
            # Fallback: min_node is root itself, select child with lowest min_loss
            return argmin(c -> c.min_loss, root.children)
        end

        return root_child
    else
        error("Unknown selection mode: $(config.selection_mode)")
    end
end

##################################################
# MCTS Optimizer Interface (compatible with OptimSetup)
##################################################

@doc raw"""
    mcts_descent(loss::Loss, param::ValuationPolydisc{S,T,N}, state::MCTSState{S,T,N}, config::MCTSConfig) where {S,T,N}

Perform one step of MCTS optimization.

This function follows the same interface as `greedy_descent` and `gradient_descent`,
making it compatible with `OptimSetup`.

# Arguments
- `loss::Loss`: The loss function structure
- `param::ValuationPolydisc{S,T,N}`: Current parameter values
- `state::MCTSState{S,T,N}`: MCTS state (includes the search tree)
- `config::MCTSConfig`: Configuration parameters

# Returns
`Tuple{ValuationPolydisc{S,T,N}, MCTSState{S,T,N}, Bool}`: New parameters,
updated state, and convergence status
"""
function mcts_descent(
        loss::Loss,
        param::ValuationPolydisc{S, T, N},
        state::MCTSState{S, T, N},
        config::MCTSConfig
) where {S, T, N}
    # Update root if param changed (shouldn't normally happen)
    if state.root.polydisc != param
        state.root = MCTSNode(param)
    end

    # TODO: currently we track convergence by checking whether the root node has children.
    # We should actually check whether it is solved, and if so just jump to the child with the best value.
    # Run MCTS search
    best_polydisc, best_node, converged = mcts_search(state.root, loss, config)

    # Update state for next step
    if config.persist_tree
        # Reuse the subtree rooted at best_node
        set_parent(best_node, nothing)  # Sever parent link for GC of old tree
        state.root = best_node
    else
        state.root = MCTSNode(best_polydisc)  # Fresh node for next iteration
    end
    state.step_count += 1

    return best_polydisc, state, converged
end

mutable struct _FlattenedMCTSState{P}
    dag::FlattenedDag{P, FlattenedMCTSNode{P}}
    root::FlattenedMCTSNode{P}
    step_count::Int
end

function _reset_flattened_root!(state::_FlattenedMCTSState, param::ValuationPolydisc)
    empty!(get_nodes(state.dag))
    return state.root = mk_node(state.dag, param)
end

function _minimum_mcts_loss(dag::FlattenedDag, node::FlattenedMCTSNode)
    loss = something(get_evaluation(node), Inf)
    best_loss = isnan(loss) ? Inf : loss
    for child in get_children(dag, node)
        best_loss = min(best_loss, _minimum_mcts_loss(dag, child))
    end
    return best_loss
end

function mcts_descent(
        loss::Loss, param::P, state::_FlattenedMCTSState{P}, config::MCTSConfig
) where {P <: ValuationPolydisc}
    dag = state.dag
    root = state.root
    if get_state(root) != param
        root = _reset_flattened_root!(state, param)
    end

    expand_state = p -> _mcts_child_polydiscs(p, config)
    evaluate_loss = node -> loss.eval([get_state(node)])[1]
    is_expanded(root) || expand!(dag, root; expand_state)
    converged = is_terminal(root)
    if converged
        if isnothing(get_evaluation(root))
            set_evaluation!(root, Float64(evaluate_loss(root)))
        end
        best_node = root
    else
        run_mcts(dag, root, config.num_simulations;
            exploration_constant = config.exploration_constant,
            expand_state, evaluate_node = evaluate_loss, value_transform = config.value_transform)
        best_node = argmin(child -> _minimum_mcts_loss(dag, child), get_children(dag, root))
    end

    best_polydisc = get_state(best_node)
    if config.persist_tree
        restrict_to_span!(dag, best_node)
        state.root = best_node
    else
        _reset_flattened_root!(state, best_polydisc)
    end
    state.step_count += 1
    return best_polydisc, state, converged
end

@doc raw"""
    mcts_descent_init(param::ValuationPolydisc{S,T,N}, loss::Loss, config::MCTSConfig=MCTSConfig()) where {S,T,N}

Initialize an optimization setup for MCTS.

# Arguments
- `param::ValuationPolydisc{S,T,N}`: Initial parameter values
- `loss::Loss`: The loss function structure
- `config::MCTSConfig`: MCTS configuration (uses defaults if not provided)

# Returns
`OptimSetup`: Configured optimization setup for MCTS
"""
function mcts_descent_init(
        param::ValuationPolydisc{S, T, N},
        loss::Loss,
        config::MCTSConfig = MCTSConfig()
) where {S, T, N}
    if config.use_flattened_tree
        @req config.selection_mode == BestLoss "Flattened MCTS requires selection_mode=BestLoss"
        dag = mk_empty_flattened_dag(typeof(param), FlattenedMCTSNode{typeof(param)})
        state = _FlattenedMCTSState(dag, mk_node(dag, param), 0)
    else
        state = MCTSState{S, T, N}(MCTSNode(param), config.start_branch, 0)
    end

    return OptimSetup(
        loss,
        param,
        (l, p, st, ctx) -> mcts_descent(l, p, st, ctx),
        state,
        config,
        false
    )
end

##################################################
# Utility Functions
##################################################

@doc raw"""
    print_tree_stats(node::MCTSNode, depth::Int=0, max_depth::Int=3)

Print statistics about the MCTS tree for debugging.
"""
function print_tree_stats(node::MCTSNode, depth::Int = 0, max_depth::Int = 3)
    if depth > max_depth
        return
    end

    indent = "  " ^ depth
    solved_str = node.is_solved ? ", SOLVED($(round(node.proven_value, digits=4)))" : ""
    terminal_str = node.is_terminal ? ", TERMINAL" : ""
    println("$(indent)Node: visits=$(node.visits), avg_value=$(round(average_value(node), digits=4)), children=$(length(get_children(node)))$(terminal_str)$(solved_str)")

    # Sort children by visits for display
    sorted_children = sort(get_children(node), by = c -> c.visits, rev = true)
    for (i, child) in enumerate(sorted_children[1:min(3, length(sorted_children))])
        print_tree_stats(child, depth + 1, max_depth)
    end
end

@doc raw"""
    get_tree_size(node::MCTSNode)

Count the total number of nodes in the MCTS tree.
"""
function get_tree_size(node::MCTSNode)
    count = 1
    for child in get_children(node)
        count += get_tree_size(child)
    end
    return count
end
