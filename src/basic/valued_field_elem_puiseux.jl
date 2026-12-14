"""
Concrete valued field element type for Puiseux series fields.

`PuiseuxSeriesValuedFieldElem{S}` wraps a Puiseux series element of type `S`
and exposes the `ValuedFieldElem` interface.
"""

@doc raw"""
    PuiseuxSeriesValuedFieldElem{S}

A wrapper around Puiseux series elements, providing the [`ValuedFieldElem`](@ref)
interface for fields with a valuation defined by a Puiseux series expansion.

# Type Parameters
- `S`: The type of the underlying Puiseux series element

# Fields
- `elem::S`: The underlying Puiseux series element

# Example
```julia
R, t = puiseux_series_field(QQ, 20, "t")
x = PuiseuxSeriesValuedFieldElem(t + t^2)
valuation(x)   # Returns 1
```
"""
struct PuiseuxSeriesValuedFieldElem{S} <: ValuedFieldElem
    elem::AbstractAlgebra.Generic.PuiseuxSeriesFieldElem{S}
end

#=============================================================================
 Constructor
=============================================================================#

@doc raw"""
    PuiseuxSeriesValuedFieldElem(x::AbstractAlgebra.Generic.PuiseuxSeriesFieldElem{S}) where S

Construct a `PuiseuxSeriesValuedFieldElem` from a Puiseux series element,
inferring the coefficient type parameter `S` automatically.
"""
function PuiseuxSeriesValuedFieldElem(x::AbstractAlgebra.Generic.PuiseuxSeriesFieldElem{S}) where {S}
    return PuiseuxSeriesValuedFieldElem{S}(x)
end

#=============================================================================
 Arithmetic Operations
=============================================================================#

function Base.:+(a::PuiseuxSeriesValuedFieldElem{S}, b::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(a.elem + b.elem)
end

function Base.:-(a::PuiseuxSeriesValuedFieldElem{S}, b::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(a.elem - b.elem)
end

function Base.:-(a::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(-a.elem)
end

function Base.:*(a::PuiseuxSeriesValuedFieldElem{S}, b::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(a.elem * b.elem)
end

function Base.:/(a::PuiseuxSeriesValuedFieldElem{S}, b::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(divexact(a.elem, b.elem))
end

function Base.://(a::PuiseuxSeriesValuedFieldElem{S}, b::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(divexact(a.elem, b.elem))
end

function Base.:*(a::Integer, b::PuiseuxSeriesValuedFieldElem{S}) where {S}
    PuiseuxSeriesValuedFieldElem{S}(a * b.elem)
end

function Base.:*(a::PuiseuxSeriesValuedFieldElem{S}, b::Integer) where {S}
    PuiseuxSeriesValuedFieldElem{S}(a.elem * b)
end

function Base.:^(a::PuiseuxSeriesValuedFieldElem{S}, n::Integer) where {S}
    PuiseuxSeriesValuedFieldElem{S}(a.elem^n)
end

#=============================================================================
 Zero and One
=============================================================================#

#=============================================================================
 Display
=============================================================================#

function Base.show(io::IO, x::PuiseuxSeriesValuedFieldElem{S}) where {S}
    print(io, "PuiseuxSeriesValuedFieldElem{", S, "}(", x.elem, ")")
end
