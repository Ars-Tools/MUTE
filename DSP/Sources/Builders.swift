//
//  Builders.swift
//  MUTE.DSP — Identical-AST `@PipeBuilder`, `@MixBuilder`, and `@StackBuilder` DSLs
//

import Foundation

// MARK: - `@MixBuilder` (`Mix { a; b; c }` === `a + b + c`)

@resultBuilder
public struct MixBuilder {
	@inlinable
	public static func buildPartialBlock<First: Stream>(first: First) -> First {
		first
	}

	@inlinable
	public static func buildPartialBlock<Acc: Stream, Next: Stream>(
		accumulated: Acc,
		next: Next
	) -> BinaryOp.Ar<AddOp<Acc.Element>, Acc, Next> where Acc.Element == Next.Element {
		accumulated + next
	}
}

///Declarative additive mix builder compiling down to the **exact same `BinaryOp.Ar<AddOp, ...>` AST** as `a + b + c`.
@inlinable
public func Mix<Out: Stream>(@MixBuilder _ content: () -> Out) -> Out {
	content()
}

// MARK: - `@StackBuilder` (`Stack { a; b; c }` === `stack(a, b, c)`)

@resultBuilder
public struct StackBuilder {
	@inlinable
	public static func buildPartialBlock<First: Stream>(first: First) -> First {
		first
	}

	@inlinable
	public static func buildPartialBlock<Acc: Stream, Next: Stream>(
		accumulated: Acc,
		next: Next
	) -> RouteStack.PairNe<Acc, Next> where Acc.Element == Next.Element {
		stack(accumulated, next)
	}
}

/// Declarative channel-stacking builder compiling down to the **exact same `RouteStack.PairNe<...>` AST** as `stack(a, b, c)`.
@inlinable
public func Stack<Out: Stream>(@StackBuilder _ content: () -> Out) -> Out {
	content()
}

// MARK: - `@PipeBuilder` (`Pipe(x) { Stage1; Stage2 }` === `Stage2.apply(to: Stage1.apply(to: x))`)

/// Composable zero-cost symbolic transformation stage (`Input -> Output`) used inside `@PipeBuilder`.
/// Because `apply(to:)` returns `Output` directly with zero wrapper struct, `Pipe(x) { ... }` produces the
/// **exact same static `struct` AST type** as nested function/operator expressions.
public protocol PipeStage<Input, Output>: Sendable {
	associatedtype Input: Stream
	associatedtype Output: Stream where Output.Element == Input.Element
	func apply(to input: Input) -> Output
}

public struct Stage<Input: Stream, Output: Stream>: PipeStage, @unchecked Sendable where Output.Element == Input.Element {
	public let transform: @Sendable (Input) -> Output

	@inlinable
	public init(_ transform: @escaping @Sendable (Input) -> Output) {
		self.transform = transform
	}

	@inlinable
	@inline(__always)
	public func apply(to input: Input) -> Output {
		transform(input)
	}
}

public struct ComposedPipeStage<First: PipeStage, Second: PipeStage>: PipeStage where First.Output == Second.Input {
	public typealias Input = First.Input
	public typealias Output = Second.Output
	public let first: First
	public let second: Second

	@inlinable
	public init(first: First, second: Second) {
		self.first = first
		self.second = second
	}

	@inlinable
	@inline(__always)
	public func apply(to input: First.Input) -> Second.Output {
		second.apply(to: first.apply(to: input))
	}
}

/// Built-in scalar gain stage (`Gain(k)` === `input * k`).
public struct Gain<Scalar: DSPScalar>: Sendable {
	public let factor: Scalar

	@inlinable
	public init(_ factor: Scalar) {
		self.factor = factor
	}

	@inlinable
	@inline(__always)
	public func apply<Input: Stream>(to input: Input) -> BinaryOp.ScalarHe<MulOp<Scalar>, Input>
	where Input.Element == Scalar {
		input * factor
	}
}

/// Built-in scalar DC offset stage (`Offset(c)` === `input + c`).
public struct Offset<Scalar: DSPScalar>: Sendable {
	public let amount: Scalar

	@inlinable
	public init(_ amount: Scalar) {
		self.amount = amount
	}

	@inlinable
	@inline(__always)
	public func apply<Input: Stream>(to input: Input) -> BinaryOp.ScalarHe<AddOp<Scalar>, Input>
	where Input.Element == Scalar {
		input + amount
	}
}

@resultBuilder
public struct PipeBuilder {
	@inlinable
	public static func buildPartialBlock<First: PipeStage>(first: First) -> First {
		first
	}

	@inlinable
	public static func buildPartialBlock<Acc: PipeStage, Next: PipeStage>(
		accumulated: Acc,
		next: Next
	) -> ComposedPipeStage<Acc, Next> where Acc.Output == Next.Input {
		ComposedPipeStage(first: accumulated, second: next)
	}

	@inlinable
	public static func buildPartialBlock<FirstStream: Stream>(first: FirstStream) -> FirstStream {
		first
	}

	@inlinable
	public static func buildPartialBlock<AccStream: Stream, NextStage: PipeStage>(
		accumulated: AccStream,
		next: NextStage
	) -> NextStage.Output where NextStage.Input == AccStream {
		next.apply(to: accumulated)
	}

	@inlinable
	public static func buildPartialBlock<AccStream: Stream>(
		accumulated: AccStream,
		next: Gain<AccStream.Element>
	) -> BinaryOp.ScalarHe<MulOp<AccStream.Element>, AccStream> {
		next.apply(to: accumulated)
	}

	@inlinable
	public static func buildPartialBlock<AccStream: Stream>(
		accumulated: AccStream,
		next: Offset<AccStream.Element>
	) -> BinaryOp.ScalarHe<AddOp<AccStream.Element>, AccStream> {
		next.apply(to: accumulated)
	}

	@inlinable
	public static func buildPartialBlock<AccStream: Stream>(
		accumulated: AccStream,
		next: Clip<AccStream.Element>
	) -> ClipOps.RangeHe<AccStream> {
		next.apply(to: accumulated)
	}

	@inlinable
	public static func buildPartialBlock<AccStream: Stream, K: Filter.Kernel>(
		accumulated: AccStream,
		next: FIRStage<K>
	) -> Filter.FIR.Kr<AccStream, JustSignal<K>, K> where K.Scalar: BinaryFloatingPoint {
		next.apply(to: accumulated)
	}
}

/// Applies a `@PipeBuilder` chain of `PipeStage`s to `input`, returning the **exact same `struct` AST** as direct composition.
@inlinable
public func Pipe<In: Stream, P: PipeStage>(_ input: In, @PipeBuilder _ stages: () -> P) -> P.Output where P.Input == In {
	stages().apply(to: input)
}

/// Applies a `@PipeBuilder` pipeline closure seeded with `input` (`Pipe(x) { $0; Gain(0.5); ... }`), returning the **exact same `struct` AST**.
@inlinable
public func Pipe<In: Stream, Out: Stream>(_ input: In, @PipeBuilder _ content: (In) -> Out) -> Out {
	content(input)
}

/// Builds a pipeline starting with a source `Stream` followed by stages (`Pipe { x; FIRStage(h); Gain(0.5); ... }`), returning the **exact same `struct` AST**.
@inlinable
public func Pipe<Out: Stream>(@PipeBuilder _ content: () -> Out) -> Out {
	content()
}
