using Test
using Oscar
using NonArchimedeanMachineLearning

@testset "Creating DAGs and nodes" begin
    dag = mk_empty_flattened_dag(Int, Node{Int}, 5)
    @test get_nodes(dag) == fill(nothing, 5)

    b = mk_node(dag, 1)
    @test get_state(b) == 1
    @test get_node(dag, 1) === b
    @test isempty(get_parents(dag, b))
    @test isempty(get_children(dag, b))

    c = mk_node(dag, 2; parent=[1])
    @test get_state(c) == 2
    @test get_node(dag, 2) === c
    @test get_parents(dag, c) == [b]
    @test isempty(get_children(dag, c))
    @test get_children(dag, b) == [c]

    # A missing child must leave the DAG intact so the insertion can be retried.
    @test_throws ErrorException mk_node_with_index(dag, 3, 4; parent=[1, 2], children=[5])
    @test get_nodes(dag)[4] === nothing
    @test get_children(dag, b) == [c]
    @test isempty(get_children(dag, c))

    e = mk_node_with_index(dag, 3, 5; parent=[1, 2])
    @test get_parents(dag, e) == [b, c]
    d = mk_node_with_index(dag, 3, 4; parent=[1, 2], children=[5])
    @test get_parents(dag, e) == [b, c, d]
    @test get_parents(dag, d) == [b, c]
    @test get_children(dag, d) == [e]

    @testset "Span" begin
        full_span = deepcopy(dag)
        restrict_to_span!(full_span, get_node(full_span, 1))
        @test findall(!isnothing, get_nodes(full_span)) == [1, 2, 4, 5]
        @test get_parents(full_span, get_node(full_span, 5)) ==
            [get_node(full_span, i) for i in [1, 2, 4]]

        subspan = deepcopy(dag)
        root = get_node(subspan, 2)
        restrict_to_span!(subspan, root)
        @test findall(!isnothing, get_nodes(subspan)) == [2, 4, 5]
        @test isempty(get_parents(subspan, root))
        @test get_parents(subspan, get_node(subspan, 4)) == [root]
        @test get_parents(subspan, get_node(subspan, 5)) == [root, get_node(subspan, 4)]
    end
end

@testset "Flattened polydisc MCTS" begin
    K = PadicField(2, 2)
    initial = ValuationPolydisc([K(0)], [0])
    first_branch, best_branch = children(initial)
    target = last(children(best_branch))
    # The best branch has a worse immediate loss and contains the best terminal point.
    objective(p) = p == target ? 0.0 : (p == first_branch ? 1.0 : 5.0)
    loss = Loss(params -> map(objective, params), nothing)

    @test MCTSConfig(use_flattened_tree = true).selection_mode == BestLoss
    @test_throws ArgumentError mcts_descent_init(initial, loss,
        MCTSConfig(use_flattened_tree = true, selection_mode = VisitCount))

    for persist_tree in (true, false)
        config = MCTSConfig(use_flattened_tree = true, num_simulations = 20,
            value_transform = identity, persist_tree = persist_tree)
        optim = mcts_descent_init(initial, loss, config)
        initial_root = optim.state.root

        @test !step!(optim)
        @test optim.param == best_branch
        @test isempty(get_parents(optim.state.dag, optim.state.root))
        @test all(node -> node !== initial_root, get_nodes(optim.state.dag))
        if persist_tree
            @test get_evaluation(optim.state.root) == 5.0
            @test get_evaluation.(get_children(optim.state.dag, optim.state.root)) == [5.0, 0.0]
        else
            @test get_visits(optim.state.root) == 0
            @test isempty(get_children(optim.state.dag, optim.state.root))
        end

        @test !step!(optim)
        @test optim.param == target
        @test step!(optim)
        @test optim.param == target
    end

    config = MCTSConfig(use_flattened_tree = true, num_simulations = 1, max_children = 1)
    optim = mcts_descent_init(initial, loss, config)
    initial_root = optim.state.root
    @test !step!(optim)
    @test length(get_children(initial_root)) == 1
    @test get_visits(optim.state.root) == 1
end

struct BoolTree
    n::Vector{Bool}
end

function Oscar.expand(state::BoolTree)
    isempty(state.n) || return BoolTree[]
    return [BoolTree([state.n; true]), BoolTree([state.n; false])]
end

NonArchimedeanMachineLearning.evaluate(state::BoolTree) = Float64(count(identity, state.n))

@testset "Basic MCTS operations" begin
    @testset "Expansion" begin
        root = FlattenedMCTSNode{BoolTree}(; state=BoolTree(Bool[]), index=1)
        dag = mk_dag_from_root(root, 3)
        @test get_nodes(dag) == [root, nothing, nothing]

        expand!(dag, root)
        children = get_children(dag, root)
        @test map(child -> get_state(child).n, children) == [[true], [false]]
        @test all(child -> get_parents(dag, child) == [root], children)
        @test is_expanded(root)
        @test !is_terminal(root)
        @test !is_solved(root)

        leaf = first(children)
        expand!(dag, leaf)
        @test isempty(get_children(dag, leaf))
        @test is_expanded(leaf)
        @test is_terminal(leaf)
        @test is_solved(leaf)

        small_root = FlattenedMCTSNode{BoolTree}(; state=BoolTree(Bool[]), index=1)
        small_dag = mk_dag_from_root(small_root, 2; static=true)
        @test_throws ErrorException expand!(small_dag, small_root)
        @test get_nodes(small_dag) == [small_root, nothing]
        @test isempty(get_children(small_dag, small_root))
        @test !is_expanded(small_root)
    end

    @testset "Run simulations" begin
        root = FlattenedMCTSNode{BoolTree}(; state=BoolTree(Bool[]), index=1)
        dag = mk_dag_from_root(root, 3; static=true)

        run_mcts(dag, root, 1)
        @test get_visits(root) == 1
        @test get_evaluation(root) == 0.0
        @test !is_solved(root)

        run_mcts(dag, root, 5)
        children = get_children(dag, root)
        @test get_static_size(dag)
        @test is_solved(root)
        @test get_visits(root) == 3
        @test get_value(root) == 1.0
        @test get_visits.(children) == [1, 1]
        @test get_evaluation.(children) == [1.0, 0.0]
        @test all(is_solved, children)
    end

    @testset "Backpropagation through a shared child" begin
        dag = mk_empty_flattened_dag(Int, FlattenedMCTSNode{Int})
        root = mk_node(dag, 1)
        a = mk_node(dag, 2; parent=[1])
        b = mk_node(dag, 3; parent=[2])
        leaf = mk_node(dag, 4; parent=[1, 3])
        set_expanded!.(get_nodes(dag), true)
        set_terminal!(leaf, true)

        backpropagate!(dag, leaf, 2.0)
        @test get_visits.(get_nodes(dag)) == [1, 1, 1, 1]
        @test get_value.(get_nodes(dag)) == [2.0, 2.0, 2.0, 2.0]
        @test all(is_solved, [root, a, b, leaf])
    end
end
