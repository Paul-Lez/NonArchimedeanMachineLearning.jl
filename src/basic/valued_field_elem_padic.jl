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
 Scalar Operations (Integer ↔ PadicValuedFieldElem)
=============================================================================#

Base.:*(a::Integer, b::PadicValuedFieldElem) = PadicValuedFieldElem(a * b.elem)
Base.:*(a::PadicValuedFieldElem, b::Integer) = PadicValuedFieldElem(a.elem * b)
Base.:^(a::PadicValuedFieldElem, n::Integer) = PadicValuedFieldElem(a.elem^n)

#=============================================================================
 Valuation and Absolute Value
=============================================================================#

@doc raw"""
    Base.abs(x::PadicValuedFieldElem)

Compute the p-adic absolute value: `|x|_p = p^(-v(x))`.
"""
Base.abs(x::PadicValuedFieldElem) = Float64(prime(x))^(-valuation(x.elem))

#=============================================================================
 Display
=============================================================================#

function Base.show(io::IO, x::PadicValuedFieldElem)
    print(io, "PadicValuedFieldElem(", x.elem, ")")
end

