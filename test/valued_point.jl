# Test file for PadicValuedFieldElem wrapper type.
#
# This file tests the PadicValuedFieldElem wrapper that encodes the prime
# and precision at the type level for compile-time optimization.

using Test
using Oscar
using NonArchimedeanMachineLearning

@testset "PadicValuedFieldElem Operations" begin
    prec = 20
    K = PadicField(2, prec)

    @testset "Construction and Accessors" begin
        # Test: Construct from PadicFieldElem
        x = PadicValuedFieldElem(K(5))

        # Test: prime and precision via runtime accessors
        @test NonArchimedeanMachineLearning.prime(x) == 2
        @test precision(x) == 20

        # Test: unwrap returns underlying element (use NonArchimedeanMachineLearning.unwrap to avoid conflict with Oscar.unwrap)
        @test NonArchimedeanMachineLearning.unwrap(x) == K(5)

        # Test: parent field
        @test parent(x) === K
    end

    @testset "Arithmetic Operations" begin
        x = PadicValuedFieldElem(K(3))
        y = PadicValuedFieldElem(K(7))

        # Addition
        z = x + y
        @test NonArchimedeanMachineLearning.unwrap(z) == K(10)

        # Subtraction
        z = y - x
        @test NonArchimedeanMachineLearning.unwrap(z) == K(4)

        # Unary minus
        z = -x
        @test NonArchimedeanMachineLearning.unwrap(z) == -K(3)

        # Multiplication
        z = x * y
        @test NonArchimedeanMachineLearning.unwrap(z) == K(21)

        # Scalar multiplication
        z = 3 * x
        @test NonArchimedeanMachineLearning.unwrap(z) == K(9)
        z = x * 3
        @test NonArchimedeanMachineLearning.unwrap(z) == K(9)

        # Exponentiation
        z = x^2
        @test NonArchimedeanMachineLearning.unwrap(z) == K(9)
    end

    @testset "Mixed PadicFieldElem Operations" begin
        x = PadicValuedFieldElem(K(6))
        y = K(2)

        @test NonArchimedeanMachineLearning.unwrap(x + y) == K(8)
        @test NonArchimedeanMachineLearning.unwrap(y + x) == K(8)
        @test NonArchimedeanMachineLearning.unwrap(x - y) == K(4)
        @test NonArchimedeanMachineLearning.unwrap(y - x) == -K(4)
        @test NonArchimedeanMachineLearning.unwrap(x * y) == K(12)
        @test NonArchimedeanMachineLearning.unwrap(y * x) == K(12)
        @test NonArchimedeanMachineLearning.unwrap(x / y) == divexact(K(6), K(2))
        @test NonArchimedeanMachineLearning.unwrap(y / x) == divexact(K(2), K(6))
    end

    @testset "Division" begin
        # Create elements that divide evenly
        x = PadicValuedFieldElem(K(6))
        y = PadicValuedFieldElem(K(2))

        z = x / y
        @test NonArchimedeanMachineLearning.unwrap(z) == divexact(K(6), K(2))

        z = x // y
        @test NonArchimedeanMachineLearning.unwrap(z) == divexact(K(6), K(2))
    end

    @testset "Comparison and Hashing" begin
        x = PadicValuedFieldElem(K(5))
        y = PadicValuedFieldElem(K(5))
        z = PadicValuedFieldElem(K(7))

        @test x == y
        @test !(x == z)
        @test x == K(5)
        @test K(5) == x
        @test !(x == K(7))

        # Hashing should be consistent
        @test hash(x) == hash(y)
        @test iszero(PadicValuedFieldElem(K(0)))
        @test isone(PadicValuedFieldElem(K(1)))
    end

    @testset "Valuation and Absolute Value" begin
        # Test: valuation of 2^3 * 5 = 40
        x = PadicValuedFieldElem(K(8))  # 8 = 2^3
        @test NonArchimedeanMachineLearning.valuation(x) == 3

        # Absolute value |2^v|_2 = 2^(-v)
        @test abs(x) == Float64(2)^(-3)

        y = PadicValuedFieldElem(K(5))  # 5 is a unit in 2-adics
        @test NonArchimedeanMachineLearning.valuation(y) == 0
        @test abs(y) == 1.0
        @test NonArchimedeanMachineLearning.unit(y) == NonArchimedeanMachineLearning.unit(K(5))
    end

    @testset "Zero and One" begin
        x = PadicValuedFieldElem(K(5))

        z = zero(x)
        @test NonArchimedeanMachineLearning.unwrap(z) == K(0)

        o = one(x)
        @test NonArchimedeanMachineLearning.unwrap(o) == K(1)

        @test NonArchimedeanMachineLearning.unwrap(Oscar.zero(typeof(x), K)) == K(0)
        @test NonArchimedeanMachineLearning.unwrap(Oscar.one(typeof(x), K)) == K(1)
    end

    @testset "Conversion" begin
        x = PadicValuedFieldElem(K(5))
        converted = convert(typeof(x), K(7))

        @test NonArchimedeanMachineLearning.unwrap(converted) == K(7)
    end

    @testset "Lift Operations" begin
        # Lift vector
        v = [K(1), K(2), K(3)]
        lifted_v = NonArchimedeanMachineLearning.lift(v)
        @test NonArchimedeanMachineLearning.unwrap(lifted_v) == v

        # Lift tuple
        t = (K(4), K(5))
        lifted_t = NonArchimedeanMachineLearning.lift(t)
        @test NonArchimedeanMachineLearning.unwrap(lifted_t) == t

        @test_throws ErrorException NonArchimedeanMachineLearning.lift(PadicFieldElem[])
        @test_throws ErrorException NonArchimedeanMachineLearning.lift(())
    end

    @testset "Unwrap Operations" begin
        x = PadicValuedFieldElem(K(1))
        y = PadicValuedFieldElem(K(2))
        z = PadicValuedFieldElem(K(3))

        # Unwrap tuple
        t = (x, y, z)
        unwrapped_t = NonArchimedeanMachineLearning.unwrap(t)
        @test unwrapped_t == (K(1), K(2), K(3))

        # Unwrap vector
        v = [x, y, z]
        unwrapped_v = NonArchimedeanMachineLearning.unwrap(v)
        @test unwrapped_v == [K(1), K(2), K(3)]
    end

    @testset "Integer Lifting" begin
        x = PadicValuedFieldElem(K(5))

        @test NonArchimedeanMachineLearning.lift(ZZ, x) == Oscar.lift(ZZ, K(5))
        @test NonArchimedeanMachineLearning.lift(ZZ, K(5)) == Oscar.lift(ZZ, K(5))
        @test NonArchimedeanMachineLearning.lift(x) == Oscar.lift(ZZ, K(5))
    end

    @testset "Different Primes" begin
        # Test with different prime
        L = PadicField(3, 15)
        x = PadicValuedFieldElem(L(5))

        @test NonArchimedeanMachineLearning.prime(x) == 3
        @test precision(x) == 15

        # Verify 3^2 = 9 has valuation 2
        y = PadicValuedFieldElem(L(9))
        @test NonArchimedeanMachineLearning.valuation(y) == 2
        @test abs(y) == Float64(3)^(-2)
    end

    @testset "Display" begin
        x = PadicValuedFieldElem(K(5))
        s = sprint(show, x)
        @test occursin("PadicValuedFieldElem", s)
        @test occursin("2", s)  # prime
        @test occursin("20", s)  # precision
    end
end
