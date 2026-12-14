"""
Abstract type hierarchy for valued field elements.

Provides a common interface for elements of valued fields (p-adic fields,
Puiseux series fields, etc.) that wraps the underlying Oscar/Nemo element
while making field-specific metadata available via the type system.

Concrete subtypes carry field metadata as compile-time type parameters.
This enables dispatch specialization (e.g., for child-generation in polydiscs)
without runtime lookups.
"""

@doc raw"""
    ValuedFieldElem

Abstract supertype for wrapper elements over valued fields.

Each concrete subtype wraps an underlying field element and exposes a uniform
interface: `unwrap`, `valuation`, `unit`, arithmetic, and comparison.
Concrete subtypes may also expose compile-time field metadata (such as the
prime for p-adic fields) via type parameters.

Subtypes:
- [`PadicValuedFieldElem`](@ref): p-adic field elements
- [`PuiseuxSeriesValuedFieldElem{S}`](@ref): Puiseux series elements
"""
abstract type ValuedFieldElem end

#=============================================================================
 Generic Interface
=============================================================================#

@doc raw"""
    unwrap(x::ValuedFieldElem)

Extract the underlying field element from a `ValuedFieldElem`.
"""
unwrap(x::ValuedFieldElem) = x.elem

@doc raw"""
    unwrap(v::NTuple{N,<:ValuedFieldElem}) where N

Unwrap a tuple of `ValuedFieldElem`s into a tuple of underlying elements.
"""
unwrap(v::NTuple{N, <:ValuedFieldElem}) where {N} = ntuple(i -> v[i].elem, N)

@doc raw"""
    unwrap(v::Vector{<:ValuedFieldElem})

Unwrap a vector of `ValuedFieldElem`s into a vector of underlying elements.
"""
unwrap(v::Vector{<:ValuedFieldElem}) = [unwrap(x) for x in v]

Base.parent(x::ValuedFieldElem) = Base.parent(unwrap(x))
Base.iszero(x::ValuedFieldElem) = iszero(unwrap(x))
Base.isone(x::ValuedFieldElem) = isone(unwrap(x))
Base.hash(x::ValuedFieldElem, h::UInt) = hash(unwrap(x), h)

@doc raw"""
    valuation(x::ValuedFieldElem)

Compute the valuation of a wrapped valued field element.
Delegates to the underlying element's valuation.
"""
valuation(x::ValuedFieldElem) = valuation(unwrap(x))

@doc raw"""
    unit(x::ValuedFieldElem)

Extract the unit part of a wrapped valued field element.
Delegates to the underlying element's unit part.
"""
unit(x::ValuedFieldElem) = unit(unwrap(x))

Base.:(==)(a::ValuedFieldElem, b::ValuedFieldElem) = unwrap(a) == unwrap(b)
Base.zero(x::ValuedFieldElem) = zero(unwrap(x))
Base.one(x::ValuedFieldElem)  = one(unwrap(x))
