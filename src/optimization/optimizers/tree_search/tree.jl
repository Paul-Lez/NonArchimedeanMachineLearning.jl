

"""
Data types:
- DAG: stores current nodes under consideration. Internally this should be an array that stores all nodes. Each node has arrays that point to the others via their indices.
- Node type.
"""

abstract type AbstractNode{S} end
"""
Abstract nodes should implement:
- get_state

Note:
- get_parent and get_children should depend on the outer dag rather than merely the node type.
"""

abstract type AbstractDag{S, T<:AbstractNode{S}} end
# Subtypes of this should implement:
"""
- get_parents, get_children methods 
- get_nodes

Goal here is that the API should not distinguish between the flattened dag approach and the
nested dag approach.
"""


mutable struct Node{S} <: AbstractNode{S}
    # Store the data of the node. 
    state::S
    # Indices of the parents in the DAG.
    parent::Vector{Int}
    # Indices of the children in the DAG.
    children::Vector{Int}
    # The index of the node in the DAG.
    index::Int
end
# TODO: do we also want to handle transposition tables in this structure?

# Maybe here the optimal thing to do is to have an absract structure too?
@Base.kwdef struct FlattenedDag{S, T<:AbstractNode{S}} <: AbstractDag{S, T}
    nodes::Vector{Union{Nothing, T}}
    staticSize::Bool=false
end

"""
Variant of flat dags used for MCTS. Main point here is that it also has extra data, 
e.g. transposition table, etc. 
"""
@Base.kwdef struct FlattenedMCTSDag{S, T<:AbstractNode{S}} <: AbstractDag{S, T}
    nodes::Vector{Union{Nothing, T}}
    staticSize::Bool=false
end

function get_nodes(dag::FlattenedDag{S, T}) where {S, T<:AbstractNode{S}}
    return dag.nodes
end

function get_static_size(dag::FlattenedDag{S, T}) where {S, T<:AbstractNode{S}}
    return dag.staticSize
end

function get_parents(dag::AbstractDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    parents = dag.nodes[node.parent]
    if any(x -> x === nothing, parents)
        error("One or more parent nodes are missing in the DAG.")
    end
    return Vector{T}(parents)
end

function get_children(dag::FlattenedDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    children = dag.nodes[node.children]
    if any(x -> x === nothing, children)
        error("One or more child nodes are missing in the DAG.")
    end
    return Vector{T}(children)
end

# TODO: here do we want to check that the parents actually lie in the DAG?
function set_parents!(dag::FlattenedDag{S, T}, node::T, parents::Vector{T}) where {S, T<:AbstractNode{S}}
    map(x -> check_node(dag, x), parents)
    node.parent = map(x -> x.index, parents)
end

# TODO: here do we want to check that the children actually lie in the DAG?
function set_children!(dag::FlattenedDag{S, T}, node::T, children::Vector{T}) where {S, T<:AbstractNode{S}}
    map(x -> check_node(dag, x), children)
    node.children = map(x -> x.index, children)
end

function set_node!(dag::FlattenedDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    index = node.index
    index > 0 || throw(BoundsError(dag.nodes, index))
    size = length(dag.nodes)
    if index > size
        if dag.staticSize
            error("Node index $index exceeds current static size $size.")
        end
    elseif dag.nodes[index] !== nothing
        error("Node with index $index already exists in the DAG.")
    end

    # Resolve all links before changing the DAG so a failed insertion leaves it intact.
    parents = map(node.parent) do i
        parent = get(dag.nodes, i, nothing)
        parent === nothing && error("Parent node with index $i does not exist in the DAG.")
        return parent
    end
    children = map(node.children) do i
        child = get(dag.nodes, i, nothing)
        child === nothing && error("Child node with index $i does not exist in the DAG.")
        return child
    end
    if index > size
        resize!(dag.nodes, index)
        fill!(view(dag.nodes, (size + 1):index), nothing)
    end
    for parent in parents
        push!(parent.children, index)
    end
    for child in children
        push!(child.parent, index)
    end
    dag.nodes[index] = node
end

# remove a node and delete it from all the parents and children that refer to it.
function remove_node!(dag::FlattenedDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    dag.nodes[node.index] = nothing
    for nodeIdx in node.parent
        parentNode = dag.nodes[nodeIdx]
        if parentNode !== nothing
            deleteat!(parentNode.children, findfirst(==(node.index), parentNode.children))
        end
    end
    for nodeIdx in node.children
        childNode = dag.nodes[nodeIdx]
        if childNode !== nothing
            deleteat!(childNode.parent, findfirst(==(node.index), childNode.parent))
        end
    end
end

function get_node(dag::FlattenedDag{S, T}, index::Int) where {S, T<:AbstractNode{S}}
    node = dag.nodes[index]
    if node === nothing
        error("Node with index $index does not exist in the DAG.")
    end
    return node
end

# Check the node is valid in the DAG.
function check_node(dag::FlattenedDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    if node.index > length(dag.nodes) || dag.nodes[node.index] === nothing
        error("Node with index $(node.index) does not exist in the DAG.")
    end
    if dag.nodes[node.index] !== node
        error("Node with index $(node.index) does not match the node in the DAG.")
    end
end

function check_index(dag::FlattenedDag{S, T}, index::Int) where {S, T<:AbstractNode{S}}
    if index > length(dag.nodes) || dag.nodes[index] === nothing
        error("Node with index $index does not exist in the DAG.")
    end
end

"""
    mk_empty_flattened_dag(S, T, size=0; static=false)

Create an empty DAG for nodes of type `T` with state type `S` and `size` available slots.
With `static=true`, the number of slots stays fixed.
"""
function mk_empty_flattened_dag(
        ::Type{S}, ::Type{T}, size::Int=0; static::Bool=false
    ) where {S, T<:AbstractNode{S}}
    return FlattenedDag{S, T}(; nodes=Vector{Union{Nothing, T}}(nothing, size), staticSize=static)
end

# This one is tricky.

@doc raw"""
Create a new node with the given state and index, and add it to the DAG, after checking that no node already has this index.
"""
function mk_node_with_index(dag::FlattenedDag{S, T}, 
    state::S, 
    index::Int; 
    parent::Vector{Int}=Int[], 
    children::Vector{Int}=Int[]) where {S, T<:AbstractNode{S}}
    # Here, we assume that T is a concrete type that can be constructed with the given arguments.
    node = T(state, parent, children, index)
    set_node!(dag, node)
    return node
end

@doc raw"""
Create a new node with the given state and add it to the DAG.
If the DAG is static, an error is thrown if there is no space for a new node.
Otherwise, the DAG is resized to accommodate the new node.
"""
function mk_node(dag::FlattenedDag{S, T}, state::S; parent::Vector{Int}=Int[], children::Vector{Int}=Int[]) where {S, T<:AbstractNode{S}}
    idx = findfirst(x -> x === nothing, dag.nodes)
    if idx === nothing
        if dag.staticSize
            error("Cannot add new node to static DAG.")
        end
        idx = length(dag.nodes) + 1
    end
    return mk_node_with_index(dag, state, idx; parent=parent, children=children)
end

"""
    mk_dag_from_root(root, size=1; static=false)

Create a DAG with `root` as its only node and space for at least `size` nodes.
With `static=true`, `size` is the fixed capacity and must include the root's index.
"""
function mk_dag_from_root(root::T, size::Int=1; static::Bool=false) where {S, T<:AbstractNode{S}}
    dag = mk_empty_flattened_dag(S, T, size; static)
    set_node!(dag, root)
    return dag
end

function get_state(node::Node{S}) where S
    return node.state
end

function set_state!(node::Node{S}, state::S) where S
    node.state = state
end

function add_child!(dag::FlattenedDag{S, Node{S}}, parent::Node{S}, child::Node{S}) where {S}
    !(child.index in parent.children) && push!(parent.children, child.index)
    !(parent.index in child.parent) && push!(child.parent, parent.index)
end

@doc raw"""
Restrict the DAG to the span of the given node, i.e. all nodes "reachable" from the given node.
Note: this modifies the dag (and the nodes of the dag) in place.
"""
function restrict_to_span!(dag::FlattenedDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    check_node(dag, node)
    reachable = Set([node.index])
    queue = [node]
    while !isempty(queue)
        currentNode = popfirst!(queue)
        for child in get_children(dag, currentNode)
            if child.index ∉ reachable
                push!(reachable, child.index)
                push!(queue, child)
            end
        end
    end
    for index in eachindex(dag.nodes)
        if index in reachable
            filter!(in(reachable), get_node(dag, index).parent)
        else
            dag.nodes[index] = nothing
        end
    end
end

@Base.kwdef mutable struct FlattenedMCTSNode{S} <: AbstractNode{S}
    # Store the data of the node. 
    state::S
    # The value of the node.
    value::Float64=0
    # The number of times the node has been visited.
    visits::Int=0
    # The index of the node in the DAG.
    index::Int
    # The indices of the parents in the DAG.
    parent::Vector{Int}=[]
    # The indices of the children in the DAG.
    children::Vector{Int}=[]
    # Whether or not the node is terminal
    is_terminal::Bool=false
    # Whether or not the node is solved
    is_solved::Bool=false
    # Whether or not the node is expanded
    is_expanded::Bool=false
    # The raw evaluation, before applying the value transform.
    # For now, initialised as nothing. 
    evaluation::Union{Float64, Nothing}=nothing
end

function FlattenedMCTSNode{S}(state::S, parent::Vector{Int}, children::Vector{Int}, index::Int) where S
    return FlattenedMCTSNode{S}(; state, parent, children, index)
end

get_state(state::FlattenedMCTSNode{S}) where S = state.state
set_state!(state::FlattenedMCTSNode{S}, new_state::S) where S = (state.state = new_state)

get_value(state::FlattenedMCTSNode{S}) where S = state.value
set_value!(state::FlattenedMCTSNode{S}, new_value::Float64) where S = (state.value = new_value)

get_visits(state::FlattenedMCTSNode{S}) where S = state.visits
set_visits!(state::FlattenedMCTSNode{S}, new_visits::Int) where S = (state.visits = new_visits)

get_index(state::FlattenedMCTSNode{S}) where S = state.index
set_index!(state::FlattenedMCTSNode{S}, new_index::Int) where S = (state.index = new_index)

get_parent(state::FlattenedMCTSNode{S}) where S = state.parent
set_parent!(state::FlattenedMCTSNode{S}, new_parent::Vector{Int}) where S = (state.parent = new_parent)

get_children(state::FlattenedMCTSNode{S}) where S = state.children
set_children!(state::FlattenedMCTSNode{S}, new_children::Vector{Int}) where S = (state.children = new_children)

is_terminal(state::FlattenedMCTSNode{S}) where S = state.is_terminal
set_terminal!(state::FlattenedMCTSNode{S}, new_terminal::Bool) where S = (state.is_terminal = new_terminal)

is_solved(state::FlattenedMCTSNode{S}) where S = state.is_solved
set_solved!(state::FlattenedMCTSNode{S}, new_solved::Bool) where S = (state.is_solved = new_solved)

is_expanded(state::FlattenedMCTSNode{S}) where S = state.is_expanded
set_expanded!(state::FlattenedMCTSNode{S}, new_expanded::Bool) where S = (state.is_expanded = new_expanded)

get_evaluation(state::FlattenedMCTSNode{S}) where S = state.evaluation
set_evaluation!(state::FlattenedMCTSNode{S}, new_evaluation::Float64) where S = (state.evaluation = new_evaluation)


@doc raw"""
    expand!(dag::FlattenedDag, node; expand_state=Oscar.expand)

Add child nodes from `expand_state(get_state(node))` and mark `node` as expanded.
When the expansion yields no child states, mark the node as terminal and solved.
"""
function expand!(
        dag::FlattenedDag{S, T}, node::T; expand_state = Oscar.expand
) where {S, T<:AbstractNode{S}}
    check_node(dag, node)
    child_states = expand_state(get_state(node))
    if get_static_size(dag)
        child_states = collect(child_states)
        length(child_states) <= count(isnothing, get_nodes(dag)) ||
            error("Cannot add all children to static DAG.")
    end
    if isempty(child_states)
        set_solved!(node, true)
        set_terminal!(node, true)
    end
    for state in child_states
        mk_node(dag, state; parent=[node.index])
    end
    set_expanded!(node, true)
end

function ucb1_score(node::FlattenedMCTSNode, parent_visits::Int, exploration_constant::Float64)
    visits = get_visits(node)
    iszero(visits) && return Inf
    return get_value(node) / visits + exploration_constant * sqrt(log(max(parent_visits, 1)) / visits)
end

"""
    select_path(dag::FlattenedDag, node; exploration_constant=1.41)

Follow the highest-scoring unsolved child by UCB1 at each expanded node.
Return the node where selection stops.
"""
function select_path(
        dag::FlattenedDag{S, FlattenedMCTSNode{S}}, node::FlattenedMCTSNode{S};
        exploration_constant::Float64=1.41
    ) where S
    check_node(dag, node)
    while is_expanded(node) && !is_solved(node)
        candidates = filter(!is_solved, get_children(dag, node))
        isempty(candidates) && break
        parent_visits = get_visits(node)
        node = argmax(child -> ucb1_score(child, parent_visits, exploration_constant), candidates)
    end
    return node
end

function evaluate(node::Union{Node, FlattenedMCTSNode})
    return evaluate(get_state(node))
end

"""
    check_solved!(dag::FlattenedDag, node)

Mark a terminal node, or an expanded node whose children are all solved, as solved.
Return the node's solved status.
"""
function check_solved!(dag::FlattenedDag{S, T}, node::T) where {S, T<:AbstractNode{S}}
    if is_terminal(node) || (is_expanded(node) && all(is_solved, get_children(dag, node)))
        set_solved!(node, true)
    end
    return is_solved(node)
end

"""
    backpropagate!(dag::FlattenedDag, node, value)

Add `value` and one visit to `node` and each ancestor, then propagate solved status.
"""
function backpropagate!(dag::FlattenedDag{S, T}, node::T, value::Float64) where {S, T<:AbstractNode{S}}
    check_node(dag, node)
    updated = Set{Int}()
    queue = [node]
    while !isempty(queue)
        current = popfirst!(queue)
        was_solved = is_solved(current)
        solved = check_solved!(dag, current)
        if current.index ∉ updated
            set_value!(current, get_value(current) + value)
            set_visits!(current, get_visits(current) + 1)
            push!(updated, current.index)
        elseif was_solved || !solved
            # A repeated visit only propagates a newly solved status.
            continue
        end
        append!(queue, get_parents(dag, current))
    end
end

"""
    run_mcts(dag::FlattenedDag, root, num_simulations; exploration_constant=1.41,
        expand_state=Oscar.expand, evaluate_node=evaluate, value_transform=identity)

Run up to `num_simulations` simulations, stopping early when `root` is solved.
Store the scalar from `evaluate_node(node)` as the node's raw evaluation and backpropagate
the transformed value. By default, `evaluate_node` calls
`NonArchimedeanMachineLearning.evaluate` on the node's state.
"""
function run_mcts(
        dag::FlattenedDag{S, FlattenedMCTSNode{S}}, root::FlattenedMCTSNode{S}, num_simulations::Int;
        exploration_constant::Float64 = 1.41, expand_state = Oscar.expand,
        evaluate_node = evaluate, value_transform = identity
    ) where S
    check_node(dag, root)
    for _ in 1:num_simulations
        is_solved(root) && break
        node = select_path(dag, root; exploration_constant)
        evaluation = evaluate_node(node)
        value = Float64(value_transform(evaluation))
        raw_evaluation = Float64(evaluation)
        is_expanded(node) || expand!(dag, node; expand_state)
        set_evaluation!(node, raw_evaluation)
        backpropagate!(dag, node, value)
    end
end

# TODO:
# - Implement FlattenedDag abstract type, and make FlattenedDag a subtype of it.
# - Make create a FlattenedDag with a transposition table structure
