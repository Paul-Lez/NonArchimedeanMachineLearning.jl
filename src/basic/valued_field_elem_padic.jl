"""
Concrete valued field element type for p-adic fields.

`PadicValuedFieldElem` wraps a p-adic field element and exposes the
`ValuedFieldElem` interface.
"""

@doc raw"""
    PadicValuedFieldElem

A wrapper around p-adic field elements, providing the [`ValuedFieldElem`](@ref)
interface.

# Fields
- `elem::PadicFieldElem`: The underlying field element

# Example
```julia
K = PadicField(2, 20)
x = PadicValuedFieldElem(K(5))
prime(x)       # Returns 2
precision(x)   # Returns 20
x + x          # Works like normal arithmetic
```
"""
struct PadicValuedFieldElem <: ValuedFieldElem
    elem::PadicFieldElem
end

#=============================================================================
 Runtime Accessors
=============================================================================#

@doc raw"""
    prime(x::PadicValuedFieldElem)

Return the prime of the underlying p-adic field.
"""
prime(x::PadicValuedFieldElem) = Int(Nemo.prime(parent(x)))

@doc raw"""
    precision(x::PadicValuedFieldElem)

Return the precision of the underlying p-adic field.
"""
Base.precision(x::PadicValuedFieldElem) = Int(Oscar.precision(parent(x)))

#=============================================================================
 Arithmetic Operations (Delegate to Oscar)
=============================================================================#

Base.:+(a::PadicValuedFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(a.elem + b.elem)
Base.:-(a::PadicValuedFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(a.elem - b.elem)
Base.:-(a::PadicValuedFieldElem) = PadicValuedFieldElem(-a.elem)
Base.:*(a::PadicValuedFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(a.elem * b.elem)
Base.:/(a::PadicValuedFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(divexact(a.elem, b.elem))
Base.://(a::PadicValuedFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(divexact(a.elem, b.elem))

#=============================================================================
 Mixed-Type Operations (PadicFieldElem ↔ PadicValuedFieldElem)
=============================================================================#

# Required for Oscar's polynomial evaluation: when evaluating
# MPoly{PadicFieldElem} at PadicValuedFieldElem values, coefficients (PadicFieldElem)
# must interact with substituted values (PadicValuedFieldElem).

Base.:+(a::PadicValuedFieldElem, b::PadicFieldElem) = PadicValuedFieldElem(a.elem + b)
Base.:+(a::PadicFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(a + b.elem)
Base.:-(a::PadicValuedFieldElem, b::PadicFieldElem) = PadicValuedFieldElem(a.elem - b)
Base.:-(a::PadicFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(a - b.elem)
Base.:*(a::PadicValuedFieldElem, b::PadicFieldElem) = PadicValuedFieldElem(a.elem * b)
Base.:*(a::PadicFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(a * b.elem)
Base.:/(a::PadicValuedFieldElem, b::PadicFieldElem) = PadicValuedFieldElem(divexact(a.elem, b))
Base.:/(a::PadicFieldElem, b::PadicValuedFieldElem) = PadicValuedFieldElem(divexact(a, b.elem))

#=============================================================================
 Scalar Operations (Integer ↔ PadicValuedFieldElem)
=============================================================================#

Base.:*(a::Integer, b::PadicValuedFieldElem) = PadicValuedFieldElem(a * b.elem)
Base.:*(a::PadicValuedFieldElem, b::Integer) = PadicValuedFieldElem(a.elem * b)
Base.:^(a::PadicValuedFieldElem, n::Integer) = PadicValuedFieldElem(a.elem^n)

#=============================================================================
 Comparison
=============================================================================#

# Allow comparison with unwrapped elements
Base.:(==)(a::PadicValuedFieldElem, b::PadicFieldElem) = a.elem == b
Base.:(==)(a::PadicFieldElem, b::PadicValuedFieldElem) = a == b.elem

#=============================================================================
 Valuation and Absolute Value
=============================================================================#

@doc raw"""
    Base.abs(x::PadicValuedFieldElem)

Compute the p-adic absolute value: `|x|_p = p^(-v(x))`.
"""
Base.abs(x::PadicValuedFieldElem) = Float64(prime(x))^(-valuation(x.elem))

#=============================================================================
 Zero and One (Type-Based)
=============================================================================#

@doc raw"""
    Oscar.zero(::Type{PadicValuedFieldElem}, K)

Return the zero element of the p-adic field `K` wrapped as a `PadicValuedFieldElem`.
Requires `K` since the type alone does not carry a field reference.
"""
Oscar.zero(::Type{PadicValuedFieldElem}, K) = PadicValuedFieldElem(Base.zero(K))

@doc raw"""
    Oscar.one(::Type{PadicValuedFieldElem}, K)

Return the one element of the p-adic field `K` wrapped as a `PadicValuedFieldElem`.
Requires `K` since the type alone does not carry a field reference.
"""
Oscar.one(::Type{PadicValuedFieldElem}, K) = PadicValuedFieldElem(Base.one(K))

#=============================================================================
 Display
=============================================================================#

function Base.show(io::IO, x::PadicValuedFieldElem)
    print(io, "PadicValuedFieldElem(", x.elem, ")")
end

#=============================================================================
 Conversion and Promotion
=============================================================================#

Base.convert(::Type{PadicValuedFieldElem}, x::PadicFieldElem) = PadicValuedFieldElem(x)
Base.promote_rule(::Type{PadicValuedFieldElem}, ::Type{PadicFieldElem}) = PadicValuedFieldElem

#=============================================================================
 Lifting Functions
=============================================================================#

@doc raw"""
    lift(v::Vector{PadicFieldElem})

Lift a vector of p-adic field elements to `PadicValuedFieldElem` wrappers.

# Example
```julia
K = PadicField(2, 20)
v = [K(1), K(2), K(3)]
lifted = lift(v)  # Vector{PadicValuedFieldElem}
```
"""
function lift(v::Vector{PadicFieldElem})
    isempty(v) && error("Cannot lift empty vector - need field information")
    return [PadicValuedFieldElem(x) for x in v]
end

@doc raw"""
    lift(t::NTuple{N,PadicFieldElem}) where N

Lift a tuple of p-adic field elements to `PadicValuedFieldElem` wrappers.
"""
function lift(t::NTuple{N, PadicFieldElem}) where {N}
    N == 0 && error("Cannot lift empty tuple - need field information")
    return ntuple(i -> PadicValuedFieldElem(t[i]), N)
end

@doc raw"""
    lift(R::ZZRing, x::PadicValuedFieldElem)

Lift a `PadicValuedFieldElem` to the integer ring ZZ.
Used primarily by `canonical_center` for polydisc hashing.
"""
lift(R::ZZRing, x::PadicValuedFieldElem) = Oscar.lift(R, x.elem)

@doc raw"""
    lift(R::ZZRing, x::PadicFieldElem)

Lift a plain p-adic field element to the integer ring ZZ.
"""
lift(R::ZZRing, x::PadicFieldElem) = Oscar.lift(R, x)

@doc raw"""
    lift(x::PadicValuedFieldElem)

Scalar lift for `PadicValuedFieldElem` to the integer ring ZZ.
"""
lift(x::PadicValuedFieldElem) = Oscar.lift(ZZ, x.elem)
