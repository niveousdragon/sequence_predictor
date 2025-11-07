# Missing Patterns Analysis

## Current Test Suite Coverage

### ✓ Well Covered
1. **Periodic patterns** (Level 1) - Simple repetition
2. **Fixed context dependencies** (Level 2) - Markov-like
3. **Hierarchical/recursive** (Level 3) - Fibonacci, nested
4. **Long-range dependencies** (Level 4) - Fixed-distance correlations
5. **Probabilistic** (Level 5) - Markov chains, burstiness
6. **Noisy patterns** (Level 6) - Pattern + noise
7. **Random/adversarial** (Level 7) - Truly random

---

## ❌ Missing Pattern Categories

### 1. **State Machine / Conditional Patterns** 🔴 HIGH PRIORITY

**What's missing**: Patterns where next symbol depends on accumulated state, not just recent context.

**Examples**:
```
Counter Pattern:
  A, B, C, reset → A, B, C, reset → ...
  (Count to N then reset)

Parity Pattern:
  Position 0,2,4,6... → use alphabet {A,B}
  Position 1,3,5,7... → use alphabet {X,Y}

Conditional Rules:
  If previous = "AB" then next = C
  If previous = "AC" then next = B
  If previous = "BC" then next = A
```

**Why important**: Tests whether models can learn state/rules vs just n-gram statistics.

**Current gap**: We test Markov (context) but not state machines (accumulated state).

---

### 2. **Multiple Interacting Periods** 🔴 HIGH PRIORITY

**What's missing**: Two or more independent periodic patterns running simultaneously.

**Examples**:
```
Period 3 + Period 5:
  Position i: symbol depends on (i mod 3, i mod 5)
  Creates pattern with period 15 (LCM)

Beat Patterns:
  Fast cycle: period 7
  Slow cycle: period 8
  Interference creates complex pattern

Phase-shifted:
  Pattern A with offset 0
  Pattern B with offset 2
  Interleaved but not synchronized
```

**Why important**: Tests whether models can decompose complex periodicity.

**Current gap**: We have single-period patterns but not multiple interacting ones.

---

### 3. **Palindromes and Mirror Patterns** 🟡 MEDIUM PRIORITY

**What's missing**: Patterns that read the same forwards and backwards, or have mirror structure.

**Examples**:
```
Palindrome:
  ABCCBA, ABCDCBA, ABCDDCBA...

Mirror with Center:
  ABC_X_CBA (X is center, sides mirror)

Nested Palindromes:
  A B C D C B A B C D E D C B A...
```

**Why important**: Tests ability to learn bidirectional dependencies (need to look ahead AND back).

**Current gap**: All our patterns are forward-only (causal). No backward dependencies.

---

### 4. **Growing/Expanding Patterns** 🟡 MEDIUM PRIORITY

**What's missing**: Patterns where structure changes systematically over time.

**Examples**:
```
Arithmetic Growth:
  A, AA, AAA, AAAA, AAAAA...
  (Runs get longer)

Period Doubling:
  A, AB, ABAB, ABABABAB...
  (Period doubles each time)

Expanding Alphabet:
  First 100: use {A,B}
  Next 100: use {A,B,C}
  Next 100: use {A,B,C,D}
```

**Why important**: Tests adaptation to non-stationary patterns.

**Current gap**: All patterns are stationary (same structure throughout).

---

### 5. **Power-Law / Zipfian Distributions** 🟡 MEDIUM PRIORITY

**What's missing**: Realistic frequency distributions like natural language.

**Examples**:
```
Zipf Distribution:
  Symbol A: 50% (rank 1)
  Symbol B: 25% (rank 2)
  Symbol C: 12.5% (rank 3)
  Symbol D: 6.25% (rank 4)
  (Frequency ∝ 1/rank)

Heavy-Tailed:
  Most symbols are common (A,B,C)
  Few symbols are very rare (X,Y,Z)
  But rare symbols are still important
```

**Why important**: Natural language has this property. Tests handling of realistic distributions.

**Current gap**: We have uniform or biased Markov, but not power-law.

---

### 6. **Approximate Repeats / Pattern Drift** 🟡 MEDIUM PRIORITY

**What's missing**: Patterns that almost repeat but with small variations.

**Examples**:
```
Noisy Repeats:
  ABCDEF, ABCDEG, ABCDEF, ABCDEH...
  (Last symbol drifts)

Gradual Drift:
  AAABBB, AAABBC, AAABCC, AABBCC...
  (Pattern slowly morphs)

Tandem Repeats with Mutation:
  ABC-ABC-ABC-ABD-ABD-ABD-ABD...
  (Copy with occasional mutation)
```

**Why important**: Tests robustness to near-patterns and ability to track changes.

**Current gap**: We have clean patterns or random noise, but not controlled drift.

---

### 7. **Regime Changes / Pattern Switching** 🟡 MEDIUM PRIORITY

**What's missing**: Sudden switches between different pattern types.

**Examples**:
```
Discrete Regime Change:
  First 200: ABCABC... (period 3)
  Next 200: XYXY... (period 2)
  Next 200: Random
  (Sudden switch, not gradual)

Mixed Regimes:
  70% of time: Pattern A
  30% of time: Pattern B
  Switches at random intervals

Seasonal:
  Every 100 symbols: switch pattern
  Pattern 1, Pattern 2, Pattern 3, Pattern 1...
```

**Why important**: Real-world data often has regime changes (market crashes, topic shifts).

**Current gap**: Each test is single-pattern. No switching between patterns.

---

### 8. **Modular Arithmetic Patterns** 🟠 LOWER PRIORITY

**What's missing**: Patterns based on mathematical properties of position.

**Examples**:
```
Prime Positions:
  At positions 2,3,5,7,11,13...: use symbol X
  At other positions: use symbol Y

Divisibility:
  If position divisible by 2: A
  If position divisible by 3: B
  If position divisible by 5: C
  Otherwise: D

Fibonacci Positions:
  At Fibonacci positions (1,1,2,3,5,8...): special symbol
```

**Why important**: Tests ability to learn mathematical rules.

**Current gap**: No position-based rules (only content-based).

---

### 9. **Copy/Reference Patterns (LZ-like)** 🟠 LOWER PRIORITY

**What's missing**: Segments that copy from earlier in sequence.

**Examples**:
```
Exact Copy:
  ABCDEF [copy from pos 0-5] ABCDEF

Copy with Offset:
  ABCDEFABC (second ABC is copy of first)

LZ77-style:
  ABCDEFABCDEFABCDEF
  (Later occurrences are references to earlier)
```

**Why important**: This is how LZ77 compression works. Tests reference-based prediction.

**Current gap**: All patterns are generative, none use copying.

---

### 10. **Chaotic Deterministic Patterns** 🟠 LOWER PRIORITY

**What's missing**: Sequences from deterministic chaos (looks random but isn't).

**Examples**:
```
Logistic Map:
  x_{n+1} = r * x_n * (1 - x_n)
  Discretize to symbols
  Appears random but is deterministic

Digits of π:
  3.14159265358979323846...
  Convert to symbols
  Compressible (via formula) but looks random

Pseudo-random with Known Seed:
  Linear congruential generator
  Deterministic but passes randomness tests
```

**Why important**: Tests whether models detect deterministic structure in apparent randomness.

**Current gap**: Level 7 has true random, but not chaotic deterministic.

---

### 11. **Grammar-Based Patterns (Context-Free)** 🟠 LOWER PRIORITY

**What's missing**: Patterns from context-free grammars (beyond Markov).

**Examples**:
```
Balanced Brackets (multiple types):
  A[BC{D}E]F
  (Multiple bracket types, properly nested)

S → aSb | ε:
  "", "ab", "aabb", "aaabbb"...
  (Classic non-regular language)

Arithmetic Expressions:
  A+B*C, (A+B)*C, A*(B+C)...
  (Valid expression grammar)
```

**Why important**: Natural language has CF grammar structure.

**Current gap**: We have balanced_parens (one type) but not full CFG.

---

### 12. **Sparse Long-Range Correlations** 🟠 LOWER PRIORITY

**What's missing**: Very specific, sparse long-distance dependencies.

**Examples**:
```
Position Doubling:
  Symbol at position i determines symbol at 2i
  i=1→A implies i=2→A
  i=5→B implies i=10→B

Fibonacci Distance:
  Symbol at position i influences position i+F(k)
  where F(k) is kth Fibonacci number

Prime Gap:
  Dependencies separated by prime numbers
```

**Why important**: Tests ability to detect very specific long-range patterns.

**Current gap**: Level 4 has fixed-gap (50), but not variable/sparse gaps.

---

## Priority Summary

### 🔴 HIGH PRIORITY (Add These First)
1. **State Machines** - Counter, parity, conditional rules
2. **Multiple Periods** - Interacting cycles, beat patterns

### 🟡 MEDIUM PRIORITY (Would Add Value)
3. **Palindromes** - Mirror patterns, bidirectional dependencies
4. **Growing Patterns** - Period doubling, arithmetic growth
5. **Power-Law Distributions** - Zipfian, realistic frequencies
6. **Pattern Drift** - Approximate repeats, gradual changes
7. **Regime Changes** - Pattern switching, non-stationary

### 🟠 LOWER PRIORITY (Nice to Have)
8. **Modular Arithmetic** - Position-based rules
9. **Copy Patterns** - LZ-like references
10. **Chaotic Deterministic** - Logistic map, π digits
11. **Context-Free Grammar** - Multiple bracket types, CFG
12. **Sparse Long-Range** - Variable-gap correlations

---

## What This Reveals About Current Predictors

### Models Will Fail On:
1. **State machines** - All models are stateless (only context)
2. **Multiple periods** - Need to decompose, not just memorize
3. **Palindromes** - Can't look ahead
4. **Growing patterns** - Assume stationarity
5. **Pattern drift** - Not adaptive enough

### Models Might Handle:
1. **Power-law** - PPM/CTW should adapt
2. **Regime changes** - Might slowly adapt
3. **Chaotic** - Will treat as random (correct approach)

### Models Should Excel At:
1. **Copy patterns** - PPM/CTW designed for this
2. **Grammar** - To extent it's approximated by context
3. **Modular arithmetic** - If period is detectable

---

## Recommended New Level Structure

### Level 8: State-Dependent Patterns ⭐ HIGH VALUE
- Counter patterns (count to N, reset)
- Parity patterns (even/odd position rules)
- Conditional rules (if-then based on context)
- Multi-state machines

**Tests**: Whether models learn rules vs statistics

### Level 9: Multi-Periodic Patterns ⭐ HIGH VALUE
- Two independent periods (period 3 × period 5)
- Phase-shifted patterns
- Beat frequencies
- Nested cycles

**Tests**: Pattern decomposition ability

### Level 10: Non-Stationary Patterns
- Period doubling (A, AB, ABAB, ...)
- Pattern drift (ABCABC → ABCABD → ABCACD)
- Regime changes (pattern switches)
- Growing alphabet

**Tests**: Adaptation to changing structure

### Level 11: Realistic Distributions
- Zipfian frequencies
- Power-law tails
- Bursty events (more sophisticated than current)
- Heavy-tailed distributions

**Tests**: Real-world applicability

---

## Implementation Complexity

### Easy to Add (< 30 lines)
- Counter patterns
- Parity patterns
- Multiple periods
- Power-law distributions
- Pattern drift
- Regime changes

### Medium Complexity (30-100 lines)
- Conditional state machines
- Palindrome generation
- Period doubling
- Copy patterns

### Hard to Add (>100 lines)
- Full CFG parser/generator
- Chaotic systems simulation
- Complex grammar patterns

---

## Expected Performance Changes

### If We Add Level 8 (State Machines):
```
Expected Results:
  All current models: 30-50% accuracy
  Why: None track state, only context

Winner: Probably PPM (highest order might approximate state)
Insight: Would show gap between n-grams and true FSMs
```

### If We Add Level 9 (Multi-Periodic):
```
Expected Results:
  Fixed N-grams: Poor (can't decompose)
  PPM/Variable-Order: Better (might find LCM period)
  CTW: Theoretical advantage (weights all periods)

Winner: CTW or PPM
Insight: Tests pattern decomposition ability
```

### If We Add Level 10 (Non-Stationary):
```
Expected Results:
  All models: Performance degrades over time
  PPM: Might adapt fastest
  N-grams: Slowest adaptation

Winner: PPM (most adaptive)
Insight: Shows limits of stationary assumptions
```

---

## Conclusion

Current suite is **good but incomplete**. Main gaps:

1. **No state-dependent patterns** (biggest gap)
2. **No multi-periodic patterns** (second biggest)
3. **All patterns are stationary** (limiting assumption)
4. **No bidirectional dependencies** (all forward-only)
5. **Simple frequency distributions** (no power laws)

**Recommendation**: Add at least Levels 8-9 to make suite comprehensive.

**Effort**: ~2-4 hours to implement all high-priority patterns.

**Value**: Would reveal new limitations of current models and guide future improvements.
