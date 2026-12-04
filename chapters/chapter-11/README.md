# Chapter 11: Large Language Models and Symbolic Reasoning

## Learning objectives

Combine generative models with tools, typed outputs, verification and explicit reasoning steps.

By the end of this chapter, you should be able to:
- Explain the chapter's core methods and assumptions.
- Identify the boundary between learned behaviour and explicit constraints.
- Design tests for normal, boundary and failure conditions.

## Key concepts

- structured generation
- tool use
- verification

## Practical activity

Validate a generated JSON-like object against a schema and domain invariants before accepting it.

## Exercises

1. Simulate a tool response and design a rule that rejects an unsupported claim.
2. Document one failure mode and a mitigation.
3. Explain what evidence should be logged for later review.

## Reflection

Which parts of an LLM workflow should be deterministic and independently testable?

## Suggested workflow

Read the corresponding book chapter, run a related lab or notebook, then extend the example with tests. All activities are educational prototypes, not validated production systems.
